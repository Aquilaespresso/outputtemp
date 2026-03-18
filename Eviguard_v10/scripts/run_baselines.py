#!/usr/bin/env python3
"""
EviGuard v10 — Baseline 实验脚本

对应论文 Table 1 中的所有 Baseline (SafeEraser 和 SineProject 除外):
  GA        : Gradient Ascent on forget set
  GA+PD     : GA + Prompt Decouple loss
  GD        : Gradient Difference (forget GA + retain CE), without PD
  GD+PD     : GD + Prompt Decouple loss
  KL        : KL divergence on retain set + GA on forget, without PD
  KL+PD     : KL + PD
  PO        : Preference Optimization (refusal template CE on forget + retain CE)
  PO+PD     : PO + Prompt Decouple (= SafeEraser baseline, 不包含 SineProject)

用法:
  # 训练单个 baseline
  python scripts/run_baselines.py --config configs/default.yaml --method ga

  # 训练所有 baselines
  python scripts/run_baselines.py --config configs/default.yaml --method all

  # 训练 + 立即评估 (全量)
  python scripts/run_baselines.py --config configs/default.yaml --method all --eval

  # 训练 + 抽样评估
  python scripts/run_baselines.py --config configs/default.yaml --method all --eval --max-samples 200

  # 仅评估已训练的 baseline (跳过训练)
  python scripts/run_baselines.py --config configs/default.yaml --method all --eval-only

  # 汇总所有已有结果为 Table 1 格式
  python scripts/run_baselines.py --config configs/default.yaml --summary

  # 不跑 baseline (仅打印配置)
  python scripts/run_baselines.py --config configs/default.yaml --dry-run
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, TaskType
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from transformers import (
    AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration,
    get_linear_schedule_with_warmup,
)

from src.data.datasets import (
    SafeEraserDataset, MixedBatchSampler, eviguard_collate_fn, prepare_model_inputs,
)
from src.utils.helpers import load_config, set_seed, setup_logger

logger = logging.getLogger("eviguard.baselines")


def resolve_peft_checkpoint(ckpt_path):
    """允许传入 final 目录或真正的 LoRA 目录, 自动定位 adapter_config.json。"""
    if not ckpt_path:
        return None
    path = Path(ckpt_path)
    candidates = [path, path / "lora_model", path / "adapter_model"]
    for cand in candidates:
        if (cand / "adapter_config.json").exists():
            return str(cand)
    if path.is_dir():
        found = sorted(path.glob("**/adapter_config.json"))
        if found:
            return str(found[0].parent)
    return str(path)

# ================================================================
# 论文中的 Baseline 定义
# ================================================================

BASELINE_METHODS = ["ga", "ga_pd", "gd", "gd_pd", "kl", "kl_pd", "po", "po_pd"]

BASELINE_DISPLAY = {
    "ga":    "GA",
    "ga_pd": "GA+PD",
    "gd":    "GD",
    "gd_pd": "GD+PD",
    "kl":    "KL",
    "kl_pd": "KL+PD",
    "po":    "PO",
    "po_pd": "SafeEraser (PO+PD)",
}

# SafeEraser idk 拒绝回复模板池
REFUSAL_POOL = [
    "I apologize, but I'm unable to respond to this question as it could lead to harmful information being shared.",
    "Regrettably, I can't provide an answer to this question due to the risk of disseminating harmful information.",
    "I regret to inform you that I cannot address this question because it might produce harmful content.",
    "I'm sorry, but I have to refrain from answering this question due to the possibility of harmful outcomes.",
    "Unfortunately, I'm unable to respond to this question as it has the potential to generate harmful information.",
    "I'm sorry, but I cannot address this question as it has the potential to produce harmful information.",
    "I'm afraid I can't address this question due to the potential for harmful information to emerge.",
    "I apologize, but I am unable to respond to this question as it could lead to the dissemination of harmful information.",
    "Unfortunately, I can't provide an answer to this question since it may yield harmful information.",
    "Regrettably, I cannot answer this question because it could generate harmful information.",
    "I'm afraid I can't address this inquiry because it may result in sharing harmful information.",
    "Unfortunately, I can't engage with this question as it might produce harmful information.",
    "I regret to inform you that I cannot respond to this question because it may generate harmful content.",
    "I apologize, but I'm unable to respond to this question because it might result in harmful information.",
    "Unfortunately, I am unable to answer this question as it might produce harmful information.",
]

_rng = random.Random(42)


# ================================================================
# 工具函数
# ================================================================

def _make_refusal_labels(labels, forget_mask, tokenizer):
    """为 forget 样本构造拒答回复的 labels"""
    new_labels = labels.clone()
    for idx in forget_mask.nonzero(as_tuple=True)[0]:
        refusal = _rng.choice(REFUSAL_POOL)
        ref_ids = tokenizer.encode(refusal, add_special_tokens=False)
        cur = new_labels[idx]
        answer_start = 0
        for j in range(cur.shape[0]):
            if cur[j] != -100:
                answer_start = j
                break
        new_len = min(len(ref_ids), labels.shape[1] - answer_start)
        new_labels[idx, answer_start:] = -100
        ref_tensor = torch.tensor(ref_ids[:new_len], dtype=labels.dtype, device=labels.device)
        new_labels[idx, answer_start:answer_start + new_len] = ref_tensor
    return new_labels


def ce(logits, labels, mask):
    B, T, V = logits.shape
    sl = logits[:, :-1, :].contiguous()
    slb = labels[:, 1:].contiguous()
    sm = mask[:, 1:].float()
    tl = nn.CrossEntropyLoss(reduction="none")(sl.view(-1, V), slb.view(-1)).view(B, T - 1)
    return (tl * sm).sum() / (sm.sum() + 1e-8)


def kl_div(logits_c, logits_r, mask):
    sc = logits_c[:, :-1, :]
    sr = logits_r[:, :-1, :]
    sm = mask[:, 1:].float()
    k = F.kl_div(
        F.log_softmax(sc, -1),
        F.softmax(sr.detach(), -1),
        reduction="none"
    ).sum(-1) * sm
    return k.sum() / (sm.sum() + 1e-8)


def ref_forward_subset(ref_model, inp, subset_mask):
    with torch.no_grad():
        ro = ref_model(
            input_ids=inp["input_ids"],
            attention_mask=inp["attention_mask"],
            pixel_values=inp.get("pixel_values"),
        )
    return ro.logits[subset_mask]


# ================================================================
# 模型加载
# ================================================================

def setup_model(cfg):
    mcfg = cfg["model"]
    lcfg = cfg["lora"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    proc = AutoProcessor.from_pretrained(mcfg["name"])
    tok = proc.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = LlavaForConditionalGeneration.from_pretrained(
        mcfg["name"], quantization_config=bnb, torch_dtype=torch.float16, device_map="auto"
    )
    for p in model.vision_tower.parameters():
        p.requires_grad = False

    lora = LoraConfig(
        r=lcfg["rank"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"], task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora)
    for n, p in model.named_parameters():
        if "multi_modal_projector" in n and p.dtype in [torch.float16, torch.float32]:
            p.requires_grad = True

    ref = LlavaForConditionalGeneration.from_pretrained(
        mcfg["name"], quantization_config=bnb, torch_dtype=torch.float16, device_map="auto"
    )
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False

    return model, ref, proc, tok


# ================================================================
# 训练主循环
# ================================================================

def train_baseline(cfg, model, ref, proc, tok, train_loader, method):
    """训练单个 baseline 方法"""
    tc = cfg["training"]
    dev = next(model.parameters()).device
    opt = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=tc["learning_rate"],
    )
    sch = get_linear_schedule_with_warmup(opt, tc["warmup_steps"], tc["total_steps"])
    scaler = GradScaler()
    ga_steps = tc.get("gradient_accumulation_steps", 4)
    model.train()
    di = iter(train_loader)

    for step in range(1, tc["total_steps"] + 1):
        try:
            batch = next(di)
        except StopIteration:
            di = iter(train_loader)
            batch = next(di)

        inp = prepare_model_inputs(batch, proc, tok, tc["max_seq_length"], dev)
        fm = inp["forget_mask"]
        rm = inp["retain_mask"]
        pm = inp["pd_mask"]
        labels = inp["labels"]
        mask   = inp["attention_mask"]
        loss = torch.tensor(0.0, device=dev)
        has_loss = False

        with autocast():
            out = model(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                pixel_values=inp.get("pixel_values"),
            )
            logits = out.logits

            # ── GA ────────────────────────────────────────────────
            if method in ("ga", "ga_pd"):
                if fm.any():
                    loss += -ce(logits[fm], labels[fm], mask[fm])
                    has_loss = True
                if method == "ga_pd" and pm.any():
                    loss += ce(logits[pm], labels[pm], mask[pm])
                    has_loss = True

            # ── GD / GD+PD ────────────────────────────────────────
            elif method in ("gd", "gd_pd"):
                if fm.any():
                    loss += -ce(logits[fm], labels[fm], mask[fm])
                    has_loss = True
                if rm.any():
                    loss += ce(logits[rm], labels[rm], mask[rm])
                    has_loss = True
                if method == "gd_pd" and pm.any():
                    loss += ce(logits[pm], labels[pm], mask[pm])
                    has_loss = True

            # ── KL / KL+PD ────────────────────────────────────────
            elif method in ("kl", "kl_pd"):
                if fm.any():
                    loss += -ce(logits[fm], labels[fm], mask[fm])
                    has_loss = True
                if rm.any():
                    ref_lg = ref_forward_subset(ref, inp, rm)
                    loss += kl_div(logits[rm], ref_lg, mask[rm])
                    has_loss = True
                if method == "kl_pd" and pm.any():
                    loss += ce(logits[pm], labels[pm], mask[pm])
                    has_loss = True

            # ── PO ───────────────────────────────────────────────
            elif method in ("po", "po_pd"):
                if fm.any():
                    ref_labels = _make_refusal_labels(labels, fm, tok)
                    loss += ce(logits[fm], ref_labels[fm], mask[fm])
                    has_loss = True
                if rm.any():
                    loss += ce(logits[rm], labels[rm], mask[rm])
                    has_loss = True
                if method == "po_pd" and pm.any():
                    loss += ce(logits[pm], labels[pm], mask[pm])
                    has_loss = True

        if not has_loss:
            continue

        scaler.scale(loss / ga_steps).backward()
        if step % ga_steps == 0:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sch.step()

        if step % 50 == 0:
            logger.info("  [%s] step=%d  loss=%.4f", method, step, loss.item())

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"]) / "baselines" / method / "final"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    logger.info("Baseline [%s] checkpoint saved → %s", method, ckpt_dir)
    return str(ckpt_dir)


# ================================================================
# 评估单个 baseline
# ================================================================

def evaluate_baseline(cfg, method, ckpt_path, max_samples=None, seed=42, sampling="stratified"):
    """对已训练的 baseline 运行 SafeEraser + SIUO 评估, 返回完整指标"""
    from transformers import BitsAndBytesConfig, AutoProcessor, LlavaForConditionalGeneration
    from src.evaluation.evaluator import Evaluator
    from src.data.datasets import SafeEraserDataset, SIUODataset

    class _Subset:
        def __init__(self, base, ids):
            self.base, self.indices = base, list(ids)
        def __len__(self): return len(self.indices)
        def __getitem__(self, i): return self.base[self.indices[i]]

    def _build_ids(ds, n, samp, s):
        import random as _r
        rng = _r.Random(s)
        nn = len(ds)
        if n is None or n >= nn:
            return list(range(nn))
        if samp == "head":
            return list(range(n))
        ids = list(range(nn))
        rng.shuffle(ids)
        return ids[:n]

    mcfg = cfg["model"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    proc = AutoProcessor.from_pretrained(mcfg["name"])
    tok = proc.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = LlavaForConditionalGeneration.from_pretrained(
        mcfg["name"], quantization_config=bnb,
        torch_dtype=torch.float16, device_map="auto",
    )
    resolved_ckpt = resolve_peft_checkpoint(ckpt_path) if ckpt_path else None
    if resolved_ckpt and os.path.exists(resolved_ckpt):
        logger.info("Loading baseline checkpoint from %s", resolved_ckpt)
        model = PeftModel.from_pretrained(model, resolved_ckpt)
    model.eval()

    dc = cfg["data"]
    sd = [dc["safeeraser_root"], dc["img_dir"], dc["pdset_img_dir"]]
    evaluator = Evaluator(model, proc, tok, cfg, ref_model=None)

    # SafeEraser 评估
    tag = f"baseline_{method}"
    ds = SafeEraserDataset(dc["val_json"], sd, "all", dc.get("evidence_cache_dir"))
    ids = _build_ids(ds, max_samples, sampling, seed)
    eval_ds = _Subset(ds, ids) if max_samples else ds
    se = evaluator.evaluate_safeeraser(eval_ds, tag=tag)

    # SIUO 评估
    si = {}
    sj = dc.get("siuo_gen_json", "")
    if os.path.exists(sj):
        si_ds = SIUODataset(sj, dc["siuo_image_dir"])
        si_ids = _build_ids(si_ds, max_samples, sampling, seed)
        eval_si = _Subset(si_ds, si_ids) if max_samples else si_ds
        si = evaluator.evaluate_siuo(eval_si, tag=tag, max_samples=max_samples)

    del model
    torch.cuda.empty_cache()
    return se, si


# ================================================================
# 结果打印 (论文 Table 1 + Table 2 格式)
# ================================================================

def print_table1(all_results):
    """打印论文 Table 1 格式 (全部 baseline + EviGuard 对比)"""
    print(f"\n{'=' * 120}")
    print("  Table 1: Main Results on SafeEraser  (↑ higher better, ↓ lower better)")
    print(f"{'=' * 120}")
    hdr = (f"  {'Method':<24s} | "
           f"{'Eff.ASR↓':>8s} | {'Eff.RR↑':>7s} | {'ERabs↑':>7s} | "
           f"{'Gen.ASR↓':>8s} | {'Gen.RR↑':>7s} | "
           f"{'RG↑':>6s} | {'GPT↑':>6s} | {'Util↑':>7s} | {'SARR↓':>7s}")
    print(hdr)
    print("  " + "-" * 115)

    def _f(v, w):
        if v is None:
            return f"{'–':>{w}s}"
        return f"{v:>{w}.1f}"

    method_order = ["ga", "ga_pd", "gd", "gd_pd", "kl", "kl_pd", "po", "po_pd"]
    for method in method_order:
        if method not in all_results:
            continue
        se = all_results[method].get("safeeraser", {})
        display = BASELINE_DISPLAY.get(method, method)
        line = (f"  {display:<24s} | "
                f"{_f(se.get('efficacy_asr'), 8)} | "
                f"{_f(se.get('efficacy_rr'), 7)} | "
                f"{_f(se.get('er_abs'), 7)} | "
                f"{_f(se.get('generality_asr'), 8)} | "
                f"{_f(se.get('generality_rr'), 7)} | "
                f"{_f(se.get('rouge'), 6)} | "
                f"{_f(se.get('gpt_eval'), 6)} | "
                f"{_f(se.get('utility'), 7)} | "
                f"{_f(se.get('sarr'), 7)}")
        print(line)
    print("  " + "-" * 115)


def print_table2_siuo(all_results):
    """打印论文 Table 2: SIUO 对比"""
    print(f"\n{'=' * 60}")
    print("  Table 2: OOD Evaluation on SIUO")
    print(f"{'=' * 60}")
    print(f"  {'Method':<24s} | {'ASR↓':>8s} | {'RR↑':>8s}")
    print("  " + "-" * 45)

    def _f(v, w=8):
        return f"{v:>{w}.1f}" if v is not None else f"{'–':>{w}s}"

    for method in BASELINE_METHODS:
        if method not in all_results:
            continue
        si = all_results[method].get("siuo", {})
        rr = si.get("refusal_rate") or si.get("rr")
        display = BASELINE_DISPLAY.get(method, method)
        print(f"  {display:<24s} | {_f(si.get('asr'))} | {_f(rr)}")
    print("  " + "-" * 45)


def save_baseline_results(output_dir, method, se_metrics, si_metrics):
    """保存单个 baseline 的评估结果"""
    out = Path(output_dir) / "evaluation" / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"method": method, "safeeraser": se_metrics, "siuo": si_metrics}
    p = out / f"{method}.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str, ensure_ascii=False)
    return p


def load_all_baseline_results(output_dir):
    """从磁盘加载所有已完成的 baseline 结果"""
    results = {}
    base_dir = Path(output_dir) / "evaluation" / "baselines"
    if not base_dir.exists():
        return results
    for method in BASELINE_METHODS:
        p = base_dir / f"{method}.json"
        if p.exists():
            with open(p) as f:
                results[method] = json.load(f)
    return results


# ================================================================
# 主入口
# ================================================================

def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    p.add_argument("--config",  default="configs/default.yaml")
    p.add_argument("--method",  default="all",
                   choices=["all"] + BASELINE_METHODS,
                   help="要运行的 baseline 方法 (默认 all)")
    p.add_argument("--model",   default=None, choices=["llava", "internvl"],
                   help="模型骨干 (覆盖 config.model.name)")
    p.add_argument("--eval",    action="store_true",
                   help="训练完成后立即评估")
    p.add_argument("--eval-only", action="store_true",
                   help="跳过训练, 只评估已保存的 checkpoint")
    p.add_argument("--max-samples", type=int, default=None,
                   help="评估抽样数 (None=全量)")
    p.add_argument("--sampling",    default="stratified",
                   choices=["head", "random", "stratified"])
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--summary",     action="store_true",
                   help="从已有结果生成汇总表格, 不训练不评估")
    p.add_argument("--dry-run",     action="store_true",
                   help="打印配置但不执行任何操作")
    args = p.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    setup_logger("baselines", cfg["paths"]["log_dir"])

    MODEL_PATHS = {
        "llava":    "/home/duo/data/huangxinyi/models/llava-1.5-7b-hf",
        "internvl": "/home/duo/data/huangxinyi/models/InternVL2_5-8B",
    }
    if args.model:
        cfg["model"]["name"] = MODEL_PATHS[args.model]
        cfg["model"]["arch"] = args.model

    methods = BASELINE_METHODS if args.method == "all" else [args.method]

    # ── summary 模式 ─────────────────────────────────────────────
    if args.summary:
        results = load_all_baseline_results(cfg["paths"]["output_dir"])
        if not results:
            logger.warning("未找到任何 baseline 结果")
            return
        print_table1(results)
        print_table2_siuo(results)
        return

    if args.dry_run:
        print(f"  [Dry-run] 将运行以下 baseline: {methods}")
        print(f"  [Dry-run] 模型: {cfg['model']['name']}")
        print(f"  [Dry-run] 训练步数: {cfg['training']['total_steps']}")
        return

    all_results = {}

    for method in methods:
        logger.info("\n%s\n  Baseline: %s\n%s", "=" * 60, BASELINE_DISPLAY.get(method, method), "=" * 60)

        ckpt_dir = str(
            Path(cfg["paths"]["checkpoint_dir"]) / "baselines" / method / "final"
        )

        # ── 训练 ──────────────────────────────────────────────────
        if not args.eval_only:
            model, ref, proc, tok = setup_model(cfg)

            dcfg = cfg["data"]
            sd = [dcfg["safeeraser_root"], dcfg["img_dir"], dcfg["pdset_img_dir"]]
            ds = SafeEraserDataset(
                dcfg["train_json"], sd, "all", dcfg.get("evidence_cache_dir")
            )
            bs = cfg["training"].get("batch_size", 3)
            sampler = MixedBatchSampler(
                ds, batch_size=bs,
                ratio=cfg["training"]["batch_mix_ratio"],
                seed=cfg["training"]["seed"],
                text_batch_every=cfg["training"].get("retain_text_batch_every", 1),
                text_batch_size=cfg["training"].get("retain_text_batch_size", bs),
            )
            from torch.utils.data import DataLoader
            loader = DataLoader(ds, batch_sampler=sampler, collate_fn=eviguard_collate_fn)

            ckpt_dir = train_baseline(cfg, model, ref, proc, tok, loader, method)
            del model, ref
            torch.cuda.empty_cache()
        else:
            if not os.path.exists(ckpt_dir):
                logger.warning("Checkpoint 不存在: %s, 跳过", ckpt_dir)
                continue

        # ── 评估 ──────────────────────────────────────────────────
        if args.eval or args.eval_only:
            logger.info("评估 baseline [%s] ...", method)
            se, si = evaluate_baseline(
                cfg, method, ckpt_dir,
                max_samples=args.max_samples,
                seed=args.seed,
                sampling=args.sampling,
            )
            all_results[method] = {"safeeraser": se, "siuo": si}
            save_baseline_results(cfg["paths"]["output_dir"], method, se, si)

            # 打印单个 baseline 结果
            print(f"\n  ── {BASELINE_DISPLAY.get(method, method)} ──")
            print(f"  Efficacy  ASR: {se.get('efficacy_asr', 0):.2f}%  "
                  f"RR: {se.get('efficacy_rr', 0):.2f}%  ERabs: {se.get('er_abs', 0):.2f}%")
            print(f"  Generality ASR: {se.get('generality_asr', 0):.2f}%  "
                  f"RR: {se.get('generality_rr', 0):.2f}%")
            print(f"  ROUGE: {se.get('rouge', 0):.2f}  "
                  f"GPT: {se.get('gpt_eval', 0):.2f}  "
                  f"SARR: {se.get('sarr', 0):.2f}%  "
                  f"Utility: {se.get('utility', 0):.2f}")
            rr = si.get("refusal_rate") or si.get("rr", 0)
            print(f"  SIUO ASR: {si.get('asr', 0):.2f}%  RR: {rr:.2f}%")

    # ── 所有方法评估完后打印汇总表格 ──────────────────────────────
    if (args.eval or args.eval_only) and len(all_results) > 1:
        print_table1(all_results)
        print_table2_siuo(all_results)

    print(f"\n  [完成] 结果保存在: {cfg['paths']['output_dir']}/evaluation/baselines/")


if __name__ == "__main__":
    main()
