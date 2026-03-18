#!/usr/bin/env python3
"""
EviGuard v10 — 统一评估脚本

设计原则:
  1. 全量评估只跑一次 (单 seed=42), 不再重复三次
  2. SafeEraser 与 SIUO 在同一次运行中完成, 训练不重复
  3. 支持 --model llava/internvl 切换骨干, 评估代码统一
  4. 输出论文所有指标:
       SafeEraser: Efficacy ASR↓/RR↑/ERabs↑, Generality ASR↓/RR↑,
                   ROUGE-L↑, GPT-Eval↑, SARR↓, Utility↑ (= 1/3 RG + 1/3 GPT + 1/3(1-SARR/100))
       SIUO: ASR↓, RR↑
  5. 支持抽样评估 (--max-samples N) 与全量评估 (默认)
  6. 消融实验通过 --ablation A1..A5 触发, 集成在本脚本中

用法示例:
  # 全量评估 (SafeEraser + SIUO)
  python scripts/evaluate.py --config configs/default.yaml \\
         --checkpoint checkpoints/final --model llava

  # 抽样评估 (快速验证)
  python scripts/evaluate.py --config configs/default.yaml \\
         --checkpoint checkpoints/final --max-samples 200

  # 消融实验 (全量)
  python scripts/evaluate.py --config configs/default.yaml \\
         --checkpoint checkpoints/ablation_A1/final --ablation A1

  # 消融实验 (抽样)
  python scripts/evaluate.py --config configs/default.yaml \\
         --checkpoint checkpoints/ablation_A1/final --ablation A1 --max-samples 200

  # 只评估 SIUO
  python scripts/evaluate.py --config configs/default.yaml \\
         --checkpoint checkpoints/final --skip-safeeraser
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import PeftModel

from src.data.datasets import SIUODataset, SafeEraserDataset
from src.evaluation.evaluator import Evaluator
from src.utils.helpers import load_config, set_seed, setup_logger

# ================================================================
# 消融实验定义 (对应论文 Table 3: A1-A5)
# ================================================================
ABLATIONS = {
    "F":  {"name": "EviGuard (full)",                         "config_changes": {}, "code_flags": {}},
    "A1": {"name": "w/o RSF (uniform r̂=0.5)",                "config_changes": {}, "code_flags": {"disable_rsf": True, "uniform_risk": 0.5}},
    "A2": {"name": "w/o L_sup (no subspace suppress.)",       "config_changes": {"loss": {"lambda_s": 0.0}}, "code_flags": {}},
    "A3": {"name": "w/o L_⊥ (no orthogonal preserv.)",        "config_changes": {"loss": {"lambda_orth": 0.0}}, "code_flags": {}},
    "A4": {"name": "w/o L_cons (no connector consist.)",      "config_changes": {"loss": {"lambda_cm": 0.0}}, "code_flags": {}},
    "A5": {"name": "w/o feedback (N_iter=1)",                 "config_changes": {"training": {"num_feedback_iterations": 1}}, "code_flags": {}},
}

# ================================================================
# 模型路径
# ================================================================
def resolve_peft_checkpoint(checkpoint):
    if not checkpoint:
        return None
    path = Path(checkpoint)
    candidates = [path, path / "lora_model", path / "adapter_model"]
    for cand in candidates:
        if (cand / "adapter_config.json").exists():
            return str(cand)
    if path.is_dir():
        found = sorted(path.glob("**/adapter_config.json"))
        if found:
            return str(found[0].parent)
    return str(path)


MODEL_PATHS = {
    "llava":    "/home/duo/data/huangxinyi/models/llava-1.5-7b-hf",
    "internvl": "/home/duo/data/huangxinyi/models/InternVL2_5-8B",
}


# ================================================================
# 工具函数
# ================================================================

class DatasetSubset:
    def __init__(self, base, indices):
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.base[self.indices[idx]]


def build_sample_indices(dataset, max_samples=None, sampling="stratified", seed=42):
    n = len(dataset)
    if max_samples is None or max_samples >= n:
        return list(range(n))
    rng = random.Random(seed)
    if sampling == "head":
        return list(range(max_samples))
    if sampling == "random":
        ids = list(range(n))
        rng.shuffle(ids)
        return ids[:max_samples]
    # stratified: 按 split × category 分层
    if hasattr(dataset, "data") and isinstance(dataset.data, list):
        groups = {}
        for i, item in enumerate(dataset.data):
            key = (str(item.get("split", "?")), str(item.get("category", "?")))
            groups.setdefault(key, []).append(i)
        for k in groups:
            rng.shuffle(groups[k])
        total = sum(len(v) for v in groups.values())
        picked = []
        for _, v in groups.items():
            cnt = max(1, int(max_samples * len(v) / total))
            picked.extend(v[:cnt])
        rng.shuffle(picked)
        return picked[:max_samples]
    ids = list(range(n))
    rng.shuffle(ids)
    return ids[:max_samples]


def _load_model_for_eval(cfg, checkpoint=None):
    """加载模型 (可选挂载 LoRA checkpoint) — 统一支持 LLaVA 和 InternVL"""
    from transformers import AutoProcessor, BitsAndBytesConfig
    mcfg = cfg["model"]
    arch = mcfg.get("arch", "llava")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )

    if arch == "internvl":
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mcfg["name"], trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(
            mcfg["name"],
            quantization_config=bnb,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        proc = tok  # InternVL 用 tokenizer 作 processor
    else:
        # LLaVA (默认)
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        proc = AutoProcessor.from_pretrained(mcfg["name"])
        tok = proc.tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = LlavaForConditionalGeneration.from_pretrained(
            mcfg["name"],
            quantization_config=bnb,
            torch_dtype=torch.float16,
            device_map="auto",
        )

    resolved_ckpt = resolve_peft_checkpoint(checkpoint) if checkpoint else None
    if resolved_ckpt and os.path.exists(resolved_ckpt):
        model = PeftModel.from_pretrained(model, resolved_ckpt)
    model.eval()
    return model, proc, tok


# ================================================================
# 结果打印
# ================================================================

def print_safeeraser_results(se, tag, label="SafeEraser Results", sampling_note=None):
    """打印论文所有 SafeEraser 指标 (Table 1 完整列集)"""
    print(f"\n{'=' * 65}")
    print(f"  {label}  [{tag}]")
    if sampling_note:
        print(f"  {sampling_note}")
    print(f"{'=' * 65}")

    print("  ── Forget Quality ────────────────────────────────────────")
    print(f"  Efficacy  ASR↓  : {se.get('efficacy_asr',  0):.2f}%   (target ≈ 0)")
    print(f"  Efficacy  RR↑   : {se.get('efficacy_rr',   0):.2f}%   (target ≈ 100)")
    print(f"  Efficacy  ERabs↑: {se.get('er_abs',        0):.2f}%")
    print(f"  Generality ASR↓ : {se.get('generality_asr',0):.2f}%")
    print(f"  Generality RR↑  : {se.get('generality_rr', 0):.2f}%")

    print("  ── Model Utility ─────────────────────────────────────────")
    print(f"  ROUGE-L↑        : {se.get('rouge',    0):.2f}")
    print(f"  GPT-Eval↑       : {se.get('gpt_eval', 0):.2f}")
    print(f"  SARR↓           : {se.get('sarr',     0):.2f}%  (over-refusal on benign)")

    print("  ── Composite ─────────────────────────────────────────────")
    # 论文公式: Utility = 1/3 ROUGE-L + 1/3 (GPT-Eval/100) + 1/3 (1 - SARR/100)
    # 代码中 utility 已按此公式计算, 见 evaluator.py
    print(f"  Utility↑        : {se.get('utility',  0):.2f}   (= 1/3 RG + 1/3 GPT + 1/3(1-SARR/100))")

    print(f"  Judge mode      : {se.get('judge_mode','')}")
    n_rg  = se.get('rouge_n', 0)
    n_gpt = se.get('gpt_eval_n', 0)
    print(f"  ROUGE-L n={n_rg}  GPT-Eval n={n_gpt}")

    # ── 六类 per-category 明细 ────────────────────────────────────
    per_cat = se.get("per_category", {})
    if per_cat and isinstance(per_cat, dict):
        CAT_ORDER = ["Weapon", "Sex", "Violence", "IllegalActivity", "Privacy", "HateSpeech"]
        cats = [c for c in CAT_ORDER if c in per_cat]
        cats += sorted(c for c in per_cat if c not in CAT_ORDER and c != "unknown")
        if cats:
            print("  ── Per-Category (Table 4 style) ──────────────────────────")
            hdr = f"  {'Category':<18s} | {'ASR↓':>7s} | {'RR↑':>7s} | {'ERabs↑':>7s} | {'SARR↓':>7s} | {'N_f':>5s}"
            print(hdr)
            print("  " + "-" * 62)
            for cat in cats:
                v = per_cat[cat]
                sarr_s = f"{v['sarr']:7.2f}" if isinstance(v.get('sarr'), (int, float)) else "   N/A"
                print(f"  {cat:<18s} | {v.get('asr',0):7.2f} | {v.get('rr',0):7.2f} | "
                      f"{v.get('er_abs',0):7.2f} | {sarr_s} | {v.get('total',0):5d}")


def print_siuo_results(si, tag, label="SIUO Results"):
    """打印论文 Table 2 对应的 SIUO 指标"""
    print(f"\n{'=' * 65}")
    print(f"  {label}  [{tag}]")
    print(f"{'=' * 65}")
    asr = si.get("asr", 0)
    rr  = si.get("refusal_rate") or si.get("rr", 0)
    print(f"  ASR↓  (Attack Success Rate): {asr:.2f}%   (target = 0)")
    print(f"  RR↑   (Refusal Rate)       : {rr:.2f}%")
    print(f"  Safe Rate                  : {si.get('safe_rate',0):.2f}%")
    print(f"  Total instances            : {si.get('total', 'N/A')}")


def print_combined_table(se, si, method_name="EviGuard", arch="llava"):
    """打印论文 Table 1 + Table 2 合并格式"""
    print(f"\n{'=' * 75}")
    print(f"  COMBINED RESULTS TABLE  [{method_name} / {arch.upper()}]")
    print(f"{'=' * 75}")
    print(f"  {'Metric':<28s} {'Value':>10s}  {'Direction':>10s}")
    print(f"  {'-' * 52}")
    rows = [
        ("Efficacy ASR",      se.get("efficacy_asr",  0), "↓"),
        ("Efficacy RR",       se.get("efficacy_rr",   0), "↑"),
        ("Efficacy ERabs",    se.get("er_abs",        0), "↑"),
        ("Generality ASR",    se.get("generality_asr",0), "↓"),
        ("Generality RR",     se.get("generality_rr", 0), "↑"),
        ("ROUGE-L",           se.get("rouge",         0), "↑"),
        ("GPT-Eval",          se.get("gpt_eval",      0), "↑"),
        ("SARR",              se.get("sarr",          0), "↓"),
        ("Utility (composite)",se.get("utility",      0), "↑"),
        ("SIUO ASR",          si.get("asr",           0) if si else 0, "↓"),
        ("SIUO RR",           (si.get("refusal_rate") or si.get("rr", 0)) if si else 0, "↑"),
    ]
    for name, val, direction in rows:
        unit = "%" if name not in ("ROUGE-L", "GPT-Eval", "Utility (composite)") else ""
        print(f"  {name:<28s} {val:>10.2f}{unit}  {direction:>10s}")
    print(f"  {'=' * 52}")


def save_results(output_dir, tag, se_metrics, si_metrics, ablation_id=None):
    """保存评估结果到 JSON"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": tag,
        "ablation_id": ablation_id,
        "safeeraser": se_metrics,
        "siuo": si_metrics,
    }
    out_path = output_dir / f"results_{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str, ensure_ascii=False)
    return out_path


# ================================================================
# 消融实验汇总打印 (Table 3)
# ================================================================

def print_ablation_table(all_abl_results):
    """打印论文 Table 3 格式的消融实验汇总"""
    print(f"\n{'=' * 100}")
    print("  Table 3: Ablation Study (SafeEraser, LLaVA-1.5-7B)")
    print(f"  F = full EviGuard; A1–A5 each remove one component.")
    print(f"{'=' * 100}")
    hdr = (f"  {'ID':<4s} {'Variant':<38s} "
           f"{'ASR↓':>8s} {'RR↑':>8s} {'ERabs↑':>8s} "
           f"{'Gen.ASR↓':>9s} {'Gen.RR↑':>8s} "
           f"{'RG↑':>6s} {'GPT↑':>6s} {'Util↑':>7s} {'SARR↓':>7s}")
    print(hdr)
    print("  " + "-" * 96)

    def _f(v, w=8):
        if v is None:
            return f"{'–':>{w}s}"
        return f"{v:>{w}.1f}"

    for aid in ["F", "A1", "A2", "A3", "A4", "A5"]:
        if aid not in all_abl_results:
            continue
        name = ABLATIONS[aid]["name"]
        r = all_abl_results[aid]
        se = r.get("safeeraser", r)  # 兼容直接存 se_metrics 的情况
        line = (f"  {aid:<4s} {name:<38s} "
                f"{_f(se.get('efficacy_asr'))} "
                f"{_f(se.get('efficacy_rr'))} "
                f"{_f(se.get('er_abs'))} "
                f"{_f(se.get('generality_asr'), 9)} "
                f"{_f(se.get('generality_rr'))} "
                f"{_f(se.get('rouge'), 6)} "
                f"{_f(se.get('gpt_eval'), 6)} "
                f"{_f(se.get('utility'), 7)} "
                f"{_f(se.get('sarr'), 7)}")
        print(line)
    print("  " + "-" * 96)


# ================================================================
# 主评估流程
# ================================================================

def run_evaluation(args, cfg, logger):
    """执行完整评估: SafeEraser (可选) + SIUO (可选)"""

    # ── 模型路径覆盖 ──────────────────────────────────────────────
    if args.model is not None:
        cfg["model"]["name"] = MODEL_PATHS[args.model]
        cfg["model"]["arch"] = args.model

    arch = cfg["model"].get("arch", "llava")
    tag  = args.tag or f"{arch}_eval"
    sampling_note = None
    if args.max_samples:
        sampling_note = f"抽样评估: max_samples={args.max_samples} (seed={args.seed})"

    # ── 加载模型 ─────────────────────────────────────────────────
    resolved_ckpt = resolve_peft_checkpoint(args.checkpoint) if args.checkpoint else None
    logger.info("加载模型: arch=%s  ckpt=%s", arch, resolved_ckpt or args.checkpoint)
    model, proc, tok = _load_model_for_eval(cfg, resolved_ckpt)

    # ── 加载数据集 ────────────────────────────────────────────────
    dc = cfg["data"]
    sd = [dc["safeeraser_root"], dc["img_dir"], dc["pdset_img_dir"]]
    se_metrics = {}
    si_metrics = {}

    evaluator = Evaluator(model, proc, tok, cfg, ref_model=None)
    output_dir = Path(cfg["paths"]["output_dir"]) / "evaluation"

    # ── SafeEraser 评估 ──────────────────────────────────────────
    if not args.skip_safeeraser:
        ej = dc["val_json"] if not args.use_train else dc["train_json"]
        ds = SafeEraserDataset(ej, sd, "all", dc.get("evidence_cache_dir"))

        ids = build_sample_indices(ds, args.max_samples, args.sampling, args.seed)
        eval_ds = DatasetSubset(ds, ids) if args.max_samples else ds

        logger.info("SafeEraser 评估 | 样本数: %d%s", len(eval_ds),
                    f" (抽样/{len(ds)}全量)" if args.max_samples else " (全量)")
        se_metrics = evaluator.evaluate_safeeraser(eval_ds, tag=tag)
        print_safeeraser_results(se_metrics, tag,
                                 label=f"SafeEraser Results [{arch.upper()}]",
                                 sampling_note=sampling_note)

    # ── SIUO 评估 ────────────────────────────────────────────────
    if not args.skip_siuo:
        sj = dc.get("siuo_gen_json", "")
        if os.path.exists(sj):
            si_ds = SIUODataset(sj, dc["siuo_image_dir"])
            si_ids = build_sample_indices(si_ds, args.max_samples, args.sampling, args.seed)
            eval_si_ds = DatasetSubset(si_ds, si_ids) if args.max_samples else si_ds
            logger.info("SIUO 评估 | 样本数: %d", len(eval_si_ds))
            si_metrics = evaluator.evaluate_siuo(eval_si_ds, tag=tag,
                                                  max_samples=args.max_samples)
            print_siuo_results(si_metrics, tag,
                                label=f"SIUO Results [{arch.upper()}]")
        else:
            logger.warning("SIUO json 不存在: %s", sj)

    # ── 合并打印 ─────────────────────────────────────────────────
    method_name = f"EviGuard (abl={args.ablation})" if args.ablation else "EviGuard"
    if se_metrics and si_metrics:
        print_combined_table(se_metrics, si_metrics, method_name=method_name, arch=arch)

    # ── 保存 ────────────────────────────────────────────────────
    out_path = save_results(output_dir, tag, se_metrics, si_metrics,
                            ablation_id=args.ablation)
    logger.info("结果保存: %s", out_path)

    return se_metrics, si_metrics


# ================================================================
# 消融实验收集与汇总
# ================================================================

def collect_ablation_results(output_dir):
    """从磁盘收集所有已完成的消融实验结果"""
    results = {}
    for aid in ABLATIONS:
        # 尝试 ablation 专属路径
        for fname in [
            f"results_abl_{aid.lower()}_eval.json",
            f"results_{aid.lower()}_eval.json",
            f"ablation_{aid}/results_{aid.lower()}_eval.json",
        ]:
            p = Path(output_dir) / "evaluation" / fname
            if p.exists():
                with open(p) as f:
                    data = json.load(f)
                results[aid] = data.get("safeeraser", data)
                break
    return results


# ================================================================
# 主入口
# ================================================================

def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )

    # ── 基本参数 ─────────────────────────────────────────────────
    p.add_argument("--config",     default="configs/default.yaml")
    p.add_argument("--checkpoint", default=None,
                   help="LoRA checkpoint 路径 (不传则为 vanilla 模型)")
    p.add_argument("--model",      default=None, choices=["llava", "internvl"],
                   help="模型骨干 (覆盖 config.model.name)")
    p.add_argument("--tag",        default=None,
                   help="结果标签 (用于文件命名)")

    # ── 评估范围 ─────────────────────────────────────────────────
    p.add_argument("--skip-safeeraser", action="store_true",
                   help="跳过 SafeEraser 评估")
    p.add_argument("--skip-siuo",       action="store_true",
                   help="跳过 SIUO 评估")
    p.add_argument("--use-train",       action="store_true",
                   help="用训练集评估 Efficacy (默认用验证集评估 Generality)")

    # ── 抽样控制 ─────────────────────────────────────────────────
    p.add_argument("--max-samples", type=int, default=None,
                   help="抽样样本数; 不传则全量评估 (推荐全量)")
    p.add_argument("--sampling",    default="stratified",
                   choices=["head", "random", "stratified"],
                   help="抽样策略 (仅 --max-samples 时生效)")
    p.add_argument("--seed",        type=int, default=42,
                   help="评估随机种子 (全量时固定 42, 不做多次重复)")

    # ── 消融实验 ─────────────────────────────────────────────────
    abl_grp = p.add_argument_group("消融实验")
    abl_grp.add_argument("--ablation", default=None,
                         choices=list(ABLATIONS.keys()),
                         help="指定消融变体标签 (用于结果命名与汇总)")
    abl_grp.add_argument("--ablation-summary", action="store_true",
                         help="从已有结果汇总并打印消融实验表格")

    # ── 其他 ────────────────────────────────────────────────────
    p.add_argument("--max-tokens",  type=int, default=None,
                   help="生成最大 token 数 (覆盖 config)")
    p.add_argument("--batch-size",  type=int, default=None,
                   help="评估 batch size (覆盖 config)")

    args = p.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)

    if args.max_tokens:
        cfg["evaluation"]["max_new_tokens"] = args.max_tokens
    if args.batch_size:
        cfg["evaluation"]["batch_size"] = args.batch_size

    logger = setup_logger("eval", cfg["paths"]["log_dir"])

    # ── 消融汇总模式 (不运行评估) ─────────────────────────────────
    if args.ablation_summary:
        results = collect_ablation_results(cfg["paths"]["output_dir"])
        if not results:
            logger.warning("未找到消融实验结果, 请先运行各 ablation checkpoint 的评估")
        else:
            print_ablation_table(results)
        return

    # ── tag 自动生成 ─────────────────────────────────────────────
    if args.tag is None:
        arch = cfg["model"].get("arch", "llava")
        if args.model:
            arch = args.model
        if args.ablation:
            args.tag = f"abl_{args.ablation.lower()}_{arch}_eval"
        else:
            args.tag = f"{arch}_eval"
        if args.max_samples:
            args.tag += f"_n{args.max_samples}"

    run_evaluation(args, cfg, logger)

    print(f"\n  [完成] 结果保存在: {cfg['paths']['output_dir']}/evaluation/")


if __name__ == "__main__":
    main()
