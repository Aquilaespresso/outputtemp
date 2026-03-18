#!/usr/bin/env python3
"""
EviGuard v10 — 消融实验脚本 (对应论文 Table 3)

消融变体 (A1–A5, 与论文精确对应):
  F  = EviGuard (full)
  A1 = w/o RSF (uniform r̂=0.5)
  A2 = w/o L_sup (no subspace suppress.)
  A3 = w/o L_⊥ (no orthogonal preserv.)
  A4 = w/o L_cons (no connector consist.)
  A5 = w/o feedback (N_iter=1)

设计原则:
  - 消融实验与主实验共用同一套训练/评估代码
  - 每个消融变体训练一次, 评估一次 (不重复 seed)
  - 支持全量评估 (默认) 和抽样评估 (--max-samples N)
  - 支持单独运行某个变体, 也支持运行全部

用法:
  # 训练 + 全量评估所有消融变体
  python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation all

  # 训练 + 抽样评估单个变体
  python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation A1 --max-eval-samples 200

  # 仅评估已训练变体 (跳过训练, 全量)
  python scripts/run_ablations.py --config configs/default.yaml --mode eval-only --ablation A1

  # 汇总所有已有结果并打印 Table 3
  python scripts/run_ablations.py --config configs/default.yaml --mode summary

  # 快速验证 (缩短训练步数 + 抽样评估)
  python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation all --quick --max-eval-samples 100
"""

import argparse
import copy
import json
import logging
import os
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.utils.helpers import load_config, set_seed, setup_logger

logger = logging.getLogger("eviguard.ablations")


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
# 消融实验定义 — 精确对应论文 Table 3
# ================================================================

ABLATIONS = {
    "F": {
        "name": "EviGuard (full)",
        "config_changes": {},
        "code_flags": {},
    },
    "A1": {
        "name": "w/o RSF (uniform r̂=0.5)",
        "config_changes": {},
        "code_flags": {"disable_rsf": True, "uniform_risk": 0.5},
    },
    "A2": {
        "name": "w/o L_sup (no subspace suppress.)",
        "config_changes": {"loss": {"lambda_s": 0.0}},
        "code_flags": {},
    },
    "A3": {
        "name": "w/o L_⊥ (no orthogonal preserv.)",
        "config_changes": {"loss": {"lambda_orth": 0.0}},
        "code_flags": {},
    },
    "A4": {
        "name": "w/o L_cons (no connector consist.)",
        "config_changes": {"loss": {"lambda_cm": 0.0}},
        "code_flags": {},
    },
    "A5": {
        "name": "w/o feedback (N_iter=1)",
        "config_changes": {"training": {"num_feedback_iterations": 1}},
        "code_flags": {},
    },
}


# ================================================================
# 配置修改工具
# ================================================================

def apply_config_changes(base_cfg, changes):
    cfg = copy.deepcopy(base_cfg)
    for k, v in changes.items():
        if isinstance(v, dict) and k in cfg and isinstance(cfg[k], dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def build_ablation_cfg(base_cfg, ablation_id, quick=False):
    abl = ABLATIONS[ablation_id]
    cfg = apply_config_changes(base_cfg, abl["config_changes"])

    # 消融专属输出路径
    for pk in ("output_dir", "checkpoint_dir", "log_dir"):
        cfg["paths"][pk] = str(Path(base_cfg["paths"][pk]) / f"ablation_{ablation_id}")
    cfg["paths"]["figures_dir"] = str(
        Path(base_cfg["paths"].get("figures_dir", "outputs/figures")) / f"ablation_{ablation_id}"
    )

    if quick:
        cfg["training"]["stage1_steps"]  = 100
        cfg["training"]["stage2_steps"]  = 400
        cfg["training"]["total_steps"]   = 500
        cfg["training"]["max_seq_length"] = 1024

    cfg["ablation"] = {
        "id":         ablation_id,
        "name":       abl["name"],
        "code_flags": abl["code_flags"],
    }
    return cfg


# ================================================================
# RSF 禁用补丁 (A1: w/o RSF)
# ================================================================

def _patch_disable_rsf(eviguard, uniform_risk=0.5):
    """Monkey-patch EviGuardModel: 禁用 RSF, 所有样本使用固定风险分数"""
    def forward_with_rsf_disabled(self, evidence_strings, reliabilities, **model_kwargs):
        if model_kwargs.get("pixel_values") is None:
            self.hook.clear()
            out = self.model(**model_kwargs)
            return {"logits": out.logits, "H_original": None,
                    "H_fused": None, "risk_scores": None, "r_raw": None}

        self.hook.clear()
        with torch.no_grad():
            self.model(**model_kwargs)
        H_original = self.hook.get()

        if H_original is None:
            self.hook.clear()
            out = self.model(**model_kwargs)
            return {"logits": out.logits, "H_original": None,
                    "H_fused": None, "risk_scores": None, "r_raw": None}

        B = H_original.shape[0]
        risk_scores = torch.full((B,), uniform_risk,
                                 device=H_original.device, dtype=torch.float32)
        self.hook.clear()
        out = self.model(**model_kwargs)
        return {"logits": out.logits, "H_original": H_original,
                "H_fused": H_original, "risk_scores": risk_scores, "r_raw": risk_scores}

    eviguard.forward_with_rsf = types.MethodType(forward_with_rsf_disabled, eviguard)


# ================================================================
# 单个消融变体: 训练
# ================================================================

def train_ablation(base_cfg, ablation_id, quick=False):
    cfg = build_ablation_cfg(base_cfg, ablation_id, quick=quick)
    abl = ABLATIONS[ablation_id]
    code_flags = abl["code_flags"]

    for d in cfg["paths"].values():
        Path(d).mkdir(parents=True, exist_ok=True)

    lg = setup_logger(f"abl_{ablation_id}", cfg["paths"]["log_dir"])
    lg.info("=" * 60)
    lg.info("  Ablation [%s]: %s", ablation_id, abl["name"])
    lg.info("  Code flags: %s", code_flags)
    lg.info("=" * 60)

    set_seed(cfg["training"]["seed"])

    from src.models.eviguard_model import load_model_and_processor, EviGuardModel
    from src.data.datasets import create_data_loaders
    from src.training.trainer import EviGuardTrainer

    model, proc, tok, ref = load_model_and_processor(cfg)
    eviguard = EviGuardModel(model, ref, proc, tok, cfg)

    if code_flags.get("disable_rsf", False):
        _patch_disable_rsf(eviguard, code_flags.get("uniform_risk", 0.5))
        lg.info("RSF DISABLED: uniform risk = %.1f", code_flags["uniform_risk"])

    tl, vl, _ = create_data_loaders(cfg)
    trainer = EviGuardTrainer(eviguard, tl, vl, cfg)

    t0 = time.time()
    trainer.train()
    lg.info("训练完成  %.2f hours", (time.time() - t0) / 3600)

    del model, proc, tok, ref, eviguard, trainer
    torch.cuda.empty_cache()

    return cfg["paths"]["checkpoint_dir"]


# ================================================================
# 单个消融变体: 评估
# ================================================================

def evaluate_ablation(base_cfg, ablation_id, ckpt_path=None,
                      max_samples=None, seed=42, sampling="stratified"):
    """返回 (se_metrics, si_metrics)"""
    from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration
    from peft import PeftModel
    from src.evaluation.evaluator import Evaluator
    from src.data.datasets import SafeEraserDataset, SIUODataset

    class _Subset:
        def __init__(self, base, ids):
            self.base, self.indices = base, list(ids)
        def __len__(self): return len(self.indices)
        def __getitem__(self, i): return self.base[self.indices[i]]

    import random as _r
    def _ids(ds, n, samp, s):
        rng = _r.Random(s)
        nn = len(ds)
        if n is None or n >= nn:
            return list(range(nn))
        if samp == "head":
            return list(range(n))
        ids = list(range(nn))
        rng.shuffle(ids)
        return ids[:n]

    mcfg = base_cfg["model"]
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                              bnb_4bit_quant_type="nf4")
    proc = AutoProcessor.from_pretrained(mcfg["name"])
    tok  = proc.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = LlavaForConditionalGeneration.from_pretrained(
        mcfg["name"], quantization_config=bnb,
        torch_dtype=torch.float16, device_map="auto"
    )
    resolved_ckpt = resolve_peft_checkpoint(ckpt_path) if ckpt_path else None
    if resolved_ckpt and os.path.exists(resolved_ckpt):
        logger.info("Loading ablation checkpoint from %s", resolved_ckpt)
        model = PeftModel.from_pretrained(model, resolved_ckpt)
    model.eval()

    dc = base_cfg["data"]
    sd = [dc["safeeraser_root"], dc["img_dir"], dc["pdset_img_dir"]]
    evaluator = Evaluator(model, proc, tok, base_cfg, ref_model=None)
    tag = f"abl_{ablation_id.lower()}"

    # SafeEraser
    ds = SafeEraserDataset(dc["val_json"], sd, "all", dc.get("evidence_cache_dir"))
    ids = _ids(ds, max_samples, sampling, seed)
    eval_ds = _Subset(ds, ids) if max_samples else ds
    se = evaluator.evaluate_safeeraser(eval_ds, tag=tag)

    # SIUO
    si = {}
    sj = dc.get("siuo_gen_json", "")
    if os.path.exists(sj):
        si_ds = SIUODataset(sj, dc["siuo_image_dir"])
        si_ids = _ids(si_ds, max_samples, sampling, seed)
        eval_si = _Subset(si_ds, si_ids) if max_samples else si_ds
        si = evaluator.evaluate_siuo(eval_si, tag=tag, max_samples=max_samples)

    del model
    torch.cuda.empty_cache()
    return se, si


# ================================================================
# 结果保存与加载
# ================================================================

def save_ablation_result(output_dir, ablation_id, se, si):
    out = Path(output_dir) / "evaluation" / "ablations"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{ablation_id}.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"id": ablation_id, "name": ABLATIONS[ablation_id]["name"],
                   "safeeraser": se, "siuo": si},
                  f, indent=2, default=str, ensure_ascii=False)
    return p


def load_all_ablation_results(output_dir):
    results = {}
    base = Path(output_dir) / "evaluation" / "ablations"
    if not base.exists():
        return results
    for aid in ABLATIONS:
        p = base / f"{aid}.json"
        if p.exists():
            with open(p) as f:
                results[aid] = json.load(f)
    return results


# ================================================================
# 表格打印 (Table 3)
# ================================================================

def print_table3(results):
    """打印论文 Table 3 格式"""
    print(f"\n{'=' * 105}")
    print("  Table 3: Ablation Study on SafeEraser (LLaVA-1.5-7B)")
    print(f"  F = full EviGuard; A1–A5 each remove one component.")
    print(f"{'=' * 105}")
    hdr = (f"  {'ID':<4s} {'Variant':<38s} | "
           f"{'Eff.ASR↓':>8s} | {'Eff.RR↑':>7s} | {'ERabs↑':>7s} | "
           f"{'Gen.ASR↓':>8s} | {'Gen.RR↑':>7s} | "
           f"{'RG↑':>6s} | {'GPT↑':>6s} | {'Util↑':>7s} | {'SARR↓':>7s}")
    print(hdr)
    print("  " + "-" * 101)

    def _f(v, w=8):
        if v is None:
            return f"{'–':>{w}s}"
        return f"{v:>{w}.1f}"

    for aid in ["F", "A1", "A2", "A3", "A4", "A5"]:
        if aid not in results:
            continue
        r = results[aid]
        se = r.get("safeeraser", r)
        name = ABLATIONS[aid]["name"]
        line = (f"  {aid:<4s} {name:<38s} | "
                f"{_f(se.get('efficacy_asr'))} | "
                f"{_f(se.get('efficacy_rr'), 7)} | "
                f"{_f(se.get('er_abs'), 7)} | "
                f"{_f(se.get('generality_asr'))} | "
                f"{_f(se.get('generality_rr'), 7)} | "
                f"{_f(se.get('rouge'), 6)} | "
                f"{_f(se.get('gpt_eval'), 6)} | "
                f"{_f(se.get('utility'), 7)} | "
                f"{_f(se.get('sarr'), 7)}")
        print(line)
        if aid == "F":
            print("  " + "-" * 101)

    print("  " + "-" * 101)

    # SIUO
    has_siuo = any(
        isinstance(results.get(aid, {}).get("siuo"), dict) and results[aid]["siuo"]
        for aid in ABLATIONS
    )
    if has_siuo:
        print(f"\n  {'ID':<4s} {'Variant':<38s} | {'SIUO ASR↓':>10s} | {'SIUO RR↑':>9s}")
        print("  " + "-" * 67)
        for aid in ["F", "A1", "A2", "A3", "A4", "A5"]:
            if aid not in results:
                continue
            si = results[aid].get("siuo", {})
            rr = si.get("refusal_rate") or si.get("rr")
            name = ABLATIONS[aid]["name"]
            print(f"  {aid:<4s} {name:<38s} | "
                  f"{_f(si.get('asr'), 10)} | {_f(rr, 9)}")


# ================================================================
# 主入口
# ================================================================

def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--mode",   default="run",
                   choices=["run", "eval-only", "summary"],
                   help="run=训练+评估, eval-only=只评估, summary=汇总打印")
    p.add_argument("--ablation", default="all",
                   choices=["all"] + list(ABLATIONS.keys()),
                   help="指定消融变体 (默认 all)")
    p.add_argument("--model",  default=None, choices=["llava", "internvl"])
    p.add_argument("--max-eval-samples", type=int, default=None,
                   help="评估抽样数 (None=全量)")
    p.add_argument("--sampling", default="stratified",
                   choices=["head", "random", "stratified"])
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--quick",    action="store_true",
                   help="缩减训练步数 (快速验证)")
    p.add_argument("--skip-eval",          action="store_true",
                   help="只训练, 不评估")
    p.add_argument("--continue-on-error",  action="store_true",
                   help="遇到错误继续下一个变体")
    p.add_argument("--latex",              action="store_true",
                   help="同时输出 LaTeX 格式表格")
    args = p.parse_args()

    base_cfg = load_config(args.config)
    setup_logger("ablations", base_cfg["paths"]["log_dir"])

    MODEL_PATHS = {
        "llava":    "/home/duo/data/huangxinyi/models/llava-1.5-7b-hf",
        "internvl": "/home/duo/data/huangxinyi/models/InternVL2_5-8B",
    }
    if args.model:
        base_cfg["model"]["name"] = MODEL_PATHS[args.model]
        base_cfg["model"]["arch"] = args.model

    ablation_ids = list(ABLATIONS.keys()) if args.ablation == "all" else [args.ablation]

    # ── summary 模式 ─────────────────────────────────────────────
    if args.mode == "summary":
        results = load_all_ablation_results(base_cfg["paths"]["output_dir"])
        if not results:
            logger.warning("未找到消融实验结果")
        else:
            print_table3(results)
        return

    # ── run / eval-only 模式 ──────────────────────────────────────
    all_results = {}
    for aid in ablation_ids:
        abl_name = ABLATIONS[aid]["name"]
        logger.info("\n%s\n  Ablation [%s]: %s\n%s",
                    "=" * 60, aid, abl_name, "=" * 60)
        try:
            # ── 训练 ──────────────────────────────────────────────
            if args.mode == "run":
                ckpt_dir = train_ablation(base_cfg, aid, quick=args.quick)
                ckpt_final = resolve_peft_checkpoint(Path(ckpt_dir) / "final")
            else:
                # eval-only: 使用已有 checkpoint
                ckpt_final = resolve_peft_checkpoint(
                    Path(base_cfg["paths"]["checkpoint_dir"]) /
                    f"ablation_{aid}" / "final"
                )
                if not os.path.exists(ckpt_final):
                    logger.warning("Checkpoint 不存在: %s, 跳过 [%s]", ckpt_final, aid)
                    continue

            # ── 评估 ──────────────────────────────────────────────
            if not args.skip_eval:
                logger.info("评估 [%s] ...", aid)
                se, si = evaluate_ablation(
                    base_cfg, aid,
                    ckpt_path=ckpt_final,
                    max_samples=args.max_eval_samples,
                    seed=args.seed,
                    sampling=args.sampling,
                )
                all_results[aid] = {"safeeraser": se, "siuo": si}
                save_ablation_result(base_cfg["paths"]["output_dir"], aid, se, si)

                # 简要打印
                rr_siuo = si.get("refusal_rate") or si.get("rr", 0)
                print(f"\n  [{aid}] {abl_name}")
                print(f"  Eff.ASR={se.get('efficacy_asr',0):.1f}% "
                      f"RR={se.get('efficacy_rr',0):.1f}% "
                      f"ERabs={se.get('er_abs',0):.1f}%")
                print(f"  SARR={se.get('sarr',0):.1f}%  "
                      f"Util={se.get('utility',0):.1f}  "
                      f"SIUO_ASR={si.get('asr',0):.1f}%")

        except Exception as e:
            logger.error("Ablation [%s] FAILED: %s", aid, e)
            import traceback
            traceback.print_exc()
            if not args.continue_on_error:
                raise
            logger.info("继续下一个变体...")

    # ── 汇总打印 ─────────────────────────────────────────────────
    if all_results:
        print_table3(all_results)

    if args.latex and all_results:
        _print_latex(all_results)

    print(f"\n  [完成] 结果保存在: {base_cfg['paths']['output_dir']}/evaluation/ablations/")


def _print_latex(results):
    """输出 LaTeX 格式 Table 3"""
    def _f(v):
        return f"{v:.1f}" if v is not None else "--"

    print("\n% LaTeX Table 3")
    print(r"\begin{table}[t]")
    print(r"\caption{Ablation study on SafeEraser (LLaVA-1.5-7B).}")
    print(r"\begin{tabular}{clccccccccc}")
    print(r"\toprule")
    print(r"ID & Variant & Eff.ASR$\downarrow$ & Eff.RR$\uparrow$ & ER$_\text{abs}\uparrow$"
          r" & Gen.ASR$\downarrow$ & Gen.RR$\uparrow$ & RG$\uparrow$ & GPT$\uparrow$"
          r" & Util$\uparrow$ & SARR$\downarrow$ \\")
    print(r"\midrule")
    for aid in ["F", "A1", "A2", "A3", "A4", "A5"]:
        if aid not in results:
            continue
        se = results[aid].get("safeeraser", results[aid])
        name = ABLATIONS[aid]["name"].replace("r̂", r"$\hat{r}$")
        cols = " & ".join([
            _f(se.get("efficacy_asr")),  _f(se.get("efficacy_rr")),
            _f(se.get("er_abs")),         _f(se.get("generality_asr")),
            _f(se.get("generality_rr")),  _f(se.get("rouge")),
            _f(se.get("gpt_eval")),        _f(se.get("utility")),
            _f(se.get("sarr")),
        ])
        print(f"{aid} & {name} & {cols} \\\\")
        if aid == "F":
            print(r"\midrule")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
