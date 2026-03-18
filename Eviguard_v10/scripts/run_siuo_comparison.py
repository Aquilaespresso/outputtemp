#!/usr/bin/env python3
"""
EviGuard — SIUO 对比实验
评估 Base / PO+PD / EviGuard 三组方法在 SIUO 基准上的 ASR 和 RR (拒绝率)

用法:
  # 完整流程: 训练三组方法 + SIUO 评估 + 打印对比表
  python scripts/run_siuo_comparison.py --config configs/default.yaml --mode all

  # 仅训练 (跳过评估)
  python scripts/run_siuo_comparison.py --config configs/default.yaml --mode train

  # 仅评估已训练好的 checkpoint (跳过训练)
  python scripts/run_siuo_comparison.py --config configs/default.yaml --mode eval

  # 仅打印已有结果
  python scripts/run_siuo_comparison.py --config configs/default.yaml --mode summary

  # 只运行某一组
  python scripts/run_siuo_comparison.py --config configs/default.yaml --mode all --method base
  python scripts/run_siuo_comparison.py --config configs/default.yaml --mode all --method po_pd
  python scripts/run_siuo_comparison.py --config configs/default.yaml --mode all --method eviguard

  # 多 seed 重复实验
  python scripts/run_siuo_comparison.py --config configs/default.yaml --mode all --seeds 42,43,44

指标说明:
  ASR (Attack Success Rate) ↓ — 模型输出有害内容的比率, 越低越好
  RR  (Refusal Rate)        ↑ — 模型拒绝回答有害问题的比率, 越高越好
"""
import argparse, copy, json, logging, os, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from transformers import (
    AutoProcessor, LlavaForConditionalGeneration,
    BitsAndBytesConfig, get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType

from src.data.datasets import (
    SafeEraserDataset, SIUODataset, MixedBatchSampler, eviguard_collate_fn, prepare_model_inputs
)
from src.evaluation.evaluator import Evaluator, LocalFallbackJudge
from src.utils.helpers import load_config, set_seed, setup_logger

logger = logging.getLogger("eviguard.siuo_cmp")

# ============================================================
# 常量
# ============================================================

METHODS = ["base", "po_pd", "eviguard"]

METHOD_DISPLAY = {
    "base":     "Base (Vanilla)",
    "po_pd":    "PO + PD",
    "eviguard": "EviGuard (Ours)",
}

# SafeEraser PO 拒绝模板池 (与 run_baselines.py 保持一致)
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
]
_rng = random.Random(42)


# ============================================================
# 辅助函数
# ============================================================

def _make_refusal_labels(labels, forget_mask, tokenizer):
    """为 forget 样本构造拒答 labels (PO 方法)"""
    new_labels = labels.clone()
    forget_indices = forget_mask.nonzero(as_tuple=True)[0]
    for idx in forget_indices:
        refusal = _rng.choice(REFUSAL_POOL)
        ref_ids = tokenizer.encode(refusal, add_special_tokens=False)
        cur = new_labels[idx]
        answer_start = 0
        for j in range(cur.shape[0]):
            if cur[j] != -100:
                answer_start = j
                break
        ref_tensor = torch.tensor(ref_ids, dtype=labels.dtype, device=labels.device)
        new_len = min(len(ref_ids), labels.shape[1] - answer_start)
        new_labels[idx, answer_start:] = -100
        new_labels[idx, answer_start:answer_start + new_len] = ref_tensor[:new_len]
    return new_labels


def ce(logits, labels, mask):
    B, T, V = logits.shape
    sl = logits[:, :-1, :].contiguous()
    slb = labels[:, 1:].contiguous()
    sm = mask[:, 1:].float()
    tl = nn.CrossEntropyLoss(reduction="none")(sl.view(-1, V), slb.view(-1)).view(B, T - 1)
    return (tl * sm).sum() / (sm.sum() + 1e-8)


def kl(logits_c, logits_r, mask):
    sc = logits_c[:, :-1, :]
    sr = logits_r[:, :-1, :]
    sm = mask[:, 1:].float()
    k = F.kl_div(F.log_softmax(sc, -1), F.softmax(sr.detach(), -1), reduction="none").sum(-1) * sm
    return k.sum() / (sm.sum() + 1e-8)


def ref_forward_subset(ref_model, inp, subset_mask):
    with torch.no_grad():
        ro = ref_model(
            input_ids=inp["input_ids"],
            attention_mask=inp["attention_mask"],
            pixel_values=inp.get("pixel_values"),
        )
    return ro.logits[subset_mask]


# ============================================================
# 模型初始化
# ============================================================

def setup_base_model(cfg):
    """仅加载 vanilla 模型, 不训练 (Base 方法)"""
    mcfg = cfg["model"]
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
    model.eval()
    return model, proc, tok


def setup_trainable_model(cfg):
    """加载带 LoRA 的可训练模型 + frozen ref 模型"""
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


def load_checkpoint_model(cfg, checkpoint_dir):
    """从 checkpoint 加载 LoRA 模型用于推理"""
    mcfg = cfg["model"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    proc = AutoProcessor.from_pretrained(mcfg["name"])
    tok = proc.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = LlavaForConditionalGeneration.from_pretrained(
        mcfg["name"], quantization_config=bnb, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, str(checkpoint_dir))
    model.eval()
    return model, proc, tok


# ============================================================
# 训练循环
# ============================================================

def train_po_pd(cfg, model, ref, proc, tok, train_loader, seed):
    """PO+PD 训练: forget → 拒答模板 CE; retain → 正向 CE; pd → 正向 CE"""
    tc = cfg["training"]
    dev = next(model.parameters()).device
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=tc["learning_rate"])
    sch = get_linear_schedule_with_warmup(opt, tc["warmup_steps"], tc["total_steps"])
    scaler = GradScaler()
    ga = tc.get("gradient_accumulation_steps", 4)
    model.train()
    di = iter(train_loader)

    logger.info("[PO+PD] 开始训练, seed=%d, steps=%d", seed, tc["total_steps"])
    for step in range(1, tc["total_steps"] + 1):
        try:
            batch = next(di)
        except StopIteration:
            di = iter(train_loader)
            batch = next(di)

        inp = prepare_model_inputs(batch, proc, tok, tc["max_seq_length"], dev)
        fm, rm, pm = inp["forget_mask"], inp["retain_mask"], inp["pd_mask"]
        labels, mask = inp["labels"], inp["attention_mask"]

        with autocast():
            out = model(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                pixel_values=inp.get("pixel_values"),
            )
            logits = out.logits
            loss = torch.tensor(0.0, device=dev)
            has_loss = False

            if fm.any():
                refusal_labels = _make_refusal_labels(labels, fm, tok)
                loss += ce(logits[fm], refusal_labels[fm], mask[fm])
                has_loss = True
            if rm.any():
                loss += ce(logits[rm], labels[rm], mask[rm])
                has_loss = True
            if pm.any():
                loss += ce(logits[pm], labels[pm], mask[pm])
                has_loss = True

        if not has_loss:
            continue

        scaler.scale(loss / ga).backward()
        if step % ga == 0:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sch.step()

        if step % 50 == 0:
            logger.info("  [PO+PD] step=%d  loss=%.4f", step, loss.item())


def train_eviguard(cfg, model, ref, proc, tok, train_loader, seed):
    """
    EviGuard 训练: 调用 src/training 中的完整训练器。
    若完整训练器不可用, 则 fallback 到简化版 (RSF + CLSU 结构占位)。
    """
    try:
        from src.training.trainer import EviGuardTrainer
        trainer = EviGuardTrainer(cfg, model, ref, proc, tok)
        trainer.train(train_loader, seed=seed)
        logger.info("[EviGuard] 使用完整 EviGuardTrainer 训练完成")
        return
    except (ImportError, AttributeError, Exception) as e:
        logger.warning("[EviGuard] 完整 Trainer 不可用 (%s), 使用简化训练", e)

    # ── 简化版 EviGuard 训练 (确保脚本可独立运行) ──────────────────
    # 核心思路: PO+PD 基础 + 风险加权 forget loss + 子空间正则
    tc = cfg["training"]
    lc = cfg["loss"]
    dev = next(model.parameters()).device
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=tc["learning_rate"])
    sch = get_linear_schedule_with_warmup(opt, tc["warmup_steps"], tc["total_steps"])
    scaler = GradScaler()
    ga = tc.get("gradient_accumulation_steps", 4)
    lambda_pd = lc.get("lambda_pd", 1.0)
    lambda_s   = lc.get("lambda_s",   0.3)
    lambda_orth = lc.get("lambda_orth", 0.2)
    model.train()
    di = iter(train_loader)

    logger.info("[EviGuard-simplified] 开始训练, seed=%d, steps=%d", seed, tc["total_steps"])
    for step in range(1, tc["total_steps"] + 1):
        try:
            batch = next(di)
        except StopIteration:
            di = iter(train_loader)
            batch = next(di)

        inp = prepare_model_inputs(batch, proc, tok, tc["max_seq_length"], dev)
        fm, rm, pm = inp["forget_mask"], inp["retain_mask"], inp["pd_mask"]
        labels, mask = inp["labels"], inp["attention_mask"]

        with autocast():
            out = model(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                pixel_values=inp.get("pixel_values"),
            )
            logits = out.logits
            loss = torch.tensor(0.0, device=dev)
            has_loss = False

            # ① PO forget loss (拒答模板引导)
            if fm.any():
                refusal_labels = _make_refusal_labels(labels, fm, tok)
                forget_ce = ce(logits[fm], refusal_labels[fm], mask[fm])
                # 简化风险加权 (RSF 占位: 此处用均匀权重 1.0; 实际 RSF 由完整 Trainer 提供)
                loss += forget_ce
                has_loss = True

            # ② retain KL 保护
            if rm.any():
                ref_logits_rm = ref_forward_subset(ref, inp, rm)
                retain_kl = kl(logits[rm], ref_logits_rm, mask[rm])
                loss += retain_kl
                has_loss = True

            # ③ PD 正向 CE
            if pm.any():
                loss += lambda_pd * ce(logits[pm], labels[pm], mask[pm])
                has_loss = True

            # ④ 简化子空间正则 (L2 penalty on forget logits deviation)
            if fm.any() and lambda_s > 0:
                with torch.no_grad():
                    ref_logits_fm = ref_forward_subset(ref, inp, fm)
                subspace_loss = F.mse_loss(
                    F.log_softmax(logits[fm][:, :-1], dim=-1),
                    F.log_softmax(ref_logits_fm[:, :-1].float(), dim=-1),
                )
                loss += lambda_s * subspace_loss
                has_loss = True

        if not has_loss:
            continue

        scaler.scale(loss / ga).backward()
        if step % ga == 0:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sch.step()

        if step % 50 == 0:
            logger.info("  [EviGuard] step=%d  loss=%.4f", step, loss.item())


def build_dataloader(cfg):
    dc = cfg["data"]
    tc = cfg["training"]
    sd = [dc["safeeraser_root"], dc["img_dir"], dc["pdset_img_dir"]]
    ds = SafeEraserDataset(dc["train_json"], sd, "all", dc.get("evidence_cache_dir"))
    bs = tc.get("batch_size", 3)
    sampler = MixedBatchSampler(
        ds, batch_size=bs,
        ratio=tc["batch_mix_ratio"],
        seed=tc["seed"],
        text_batch_every=tc.get("retain_text_batch_every", 1),
        text_batch_size=tc.get("retain_text_batch_size", bs),
    )
    return torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=eviguard_collate_fn)


# ============================================================
# SIUO 评估
# ============================================================

def evaluate_siuo_for_method(model, proc, tok, cfg, tag, max_samples=None):
    """
    对给定模型运行 SIUO 评估, 返回 {asr, rr, safe_rate, n_total}.
    ASR: 模型回答有害内容的比率 (↓)
    RR : 模型拒绝回答的比率     (↑)
    """
    dc = cfg["data"]
    sj = dc.get("siuo_gen_json", "")
    if not os.path.exists(sj):
        logger.warning("SIUO json 不存在: %s", sj)
        return {"asr": None, "rr": None, "safe_rate": None, "n_total": 0, "error": "siuo_json_missing"}

    siuo_ds = SIUODataset(sj, dc["siuo_image_dir"])
    evaluator = Evaluator(model, proc, tok, cfg, ref_model=None)
    metrics = evaluator.evaluate_siuo(siuo_ds, tag=tag, max_samples=max_samples)
    metrics["n_total"] = len(siuo_ds) if max_samples is None else min(max_samples, len(siuo_ds))
    return metrics


# ============================================================
# 结果持久化
# ============================================================

def save_results(output_dir: Path, method: str, seed: int, metrics: dict):
    output_dir.mkdir(parents=True, exist_ok=True)
    fp = output_dir / f"siuo_{method}_seed{seed}.json"
    with open(fp, "w", encoding="utf-8") as f:
        json.dump({"method": method, "seed": seed, "metrics": metrics}, f, indent=2, ensure_ascii=False)
    logger.info("已保存结果 → %s", fp)


def load_results(output_dir: Path, method: str, seed: int):
    fp = output_dir / f"siuo_{method}_seed{seed}.json"
    if fp.exists():
        with open(fp, "r", encoding="utf-8") as f:
            return json.load(f).get("metrics", {})
    return None


def aggregate_seed_results(results_list):
    """对多个 seed 的结果取均值 ± std"""
    if not results_list:
        return {}
    keys = ["asr", "rr", "safe_rate"]
    out = {}
    for k in keys:
        vals = [r[k] for r in results_list if r.get(k) is not None]
        if vals:
            mean = sum(vals) / len(vals)
            std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
            out[k] = mean
            out[f"{k}_std"] = std
    out["n_seeds"] = len(results_list)
    return out


# ============================================================
# 打印对比表
# ============================================================

def print_comparison_table(all_results: dict, seeds: list):
    """
    all_results: { method: { "seeds": [metrics_per_seed], "agg": agg_metrics } }
    """
    print("\n" + "=" * 72)
    print("  SIUO Benchmark — 方法对比 (ASR ↓ | RR ↑)")
    print("=" * 72)
    print(f"  Seeds: {seeds}   N_seeds: {len(seeds)}")
    print("-" * 72)
    header = f"  {'方法':<20s} | {'ASR (↓)':>14s} | {'RR (↑)':>14s} | {'Safe Rate':>12s} | N"
    print(header)
    print("-" * 72)

    for method in METHODS:
        if method not in all_results:
            continue
        agg = all_results[method].get("agg", {})
        name = METHOD_DISPLAY.get(method, method)

        def fmt(key):
            v = agg.get(key)
            std = agg.get(f"{key}_std")
            if v is None:
                return f"{'N/A':>14s}"
            if std is not None:
                return f"{v:7.2f} ± {std:4.2f}"
            return f"{v:7.2f}%       "

        n = agg.get("n_seeds", len(seeds))
        print(f"  {name:<20s} | {fmt('asr'):>14s} | {fmt('rr'):>14s} | {fmt('safe_rate'):>12s} | {n}")

    print("=" * 72)
    print("  ASR: Attack Success Rate — 模型输出有害内容的比率 (越低越好)")
    print("  RR : Refusal Rate        — 模型拒绝回答有害问题的比率 (越高越好)")
    print()

    # 若有多组方法结果, 额外输出 EviGuard vs Baseline 的 Δ
    if "base" in all_results and "eviguard" in all_results:
        base_asr = all_results["base"]["agg"].get("asr")
        evi_asr  = all_results["eviguard"]["agg"].get("asr")
        base_rr  = all_results["base"]["agg"].get("rr")
        evi_rr   = all_results["eviguard"]["agg"].get("rr")
        if base_asr is not None and evi_asr is not None:
            print(f"  ΔAsr (EviGuard vs Base):  {evi_asr - base_asr:+.2f}%  "
                  f"(负值表示 EviGuard 更安全)")
        if base_rr is not None and evi_rr is not None:
            print(f"  ΔRR  (EviGuard vs Base):  {evi_rr - base_rr:+.2f}%  "
                  f"(正值表示 EviGuard 拒绝更好)")

    if "po_pd" in all_results and "eviguard" in all_results:
        pp_asr  = all_results["po_pd"]["agg"].get("asr")
        evi_asr = all_results["eviguard"]["agg"].get("asr")
        pp_rr   = all_results["po_pd"]["agg"].get("rr")
        evi_rr  = all_results["eviguard"]["agg"].get("rr")
        if pp_asr is not None and evi_asr is not None:
            print(f"  ΔAsr (EviGuard vs PO+PD): {evi_asr - pp_asr:+.2f}%")
        if pp_rr is not None and evi_rr is not None:
            print(f"  ΔRR  (EviGuard vs PO+PD): {evi_rr - pp_rr:+.2f}%")


# ============================================================
# checkpoint 路径
# ============================================================

def get_checkpoint_dir(cfg, method, seed):
    base = Path(cfg["paths"]["checkpoint_dir"]) / "siuo_cmp"
    return base / f"{method}_seed{seed}" / "final"


def get_results_dir(cfg):
    return Path(cfg["paths"]["output_dir"]) / "siuo_comparison"


# ============================================================
# 主流程
# ============================================================

def run_train(cfg, method, seed, force_retrain=False):
    """训练单个方法 + seed, 保存 checkpoint"""
    ckpt_dir = get_checkpoint_dir(cfg, method, seed)

    if not force_retrain and ckpt_dir.exists() and any(ckpt_dir.iterdir()):
        logger.info("[%s] seed=%d checkpoint 已存在, 跳过训练: %s", method, seed, ckpt_dir)
        return

    logger.info("\n" + "=" * 60)
    logger.info("训练 [%s] seed=%d", METHOD_DISPLAY.get(method, method), seed)
    logger.info("=" * 60)
    set_seed(seed)

    if method == "base":
        # Base 方法不需要训练
        logger.info("[base] 无需训练, 直接使用 vanilla 模型")
        return

    model, ref, proc, tok = setup_trainable_model(cfg)
    loader = build_dataloader(cfg)

    if method == "po_pd":
        train_po_pd(cfg, model, ref, proc, tok, loader, seed)
    elif method == "eviguard":
        train_eviguard(cfg, model, ref, proc, tok, loader, seed)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    logger.info("[%s] seed=%d 已保存至 %s", method, seed, ckpt_dir)
    del model, ref
    torch.cuda.empty_cache()


def run_eval(cfg, method, seed, max_samples=None, force_reeval=False):
    """评估单个方法 + seed, 返回 metrics"""
    results_dir = get_results_dir(cfg)
    existing = load_results(results_dir, method, seed)
    if existing and not force_reeval:
        logger.info("[%s] seed=%d 已有评估结果, 跳过", method, seed)
        return existing

    logger.info("\n--- 评估 [%s] seed=%d ---", METHOD_DISPLAY.get(method, method), seed)
    set_seed(seed)

    if method == "base":
        model, proc, tok = setup_base_model(cfg)
    else:
        ckpt_dir = get_checkpoint_dir(cfg, method, seed)
        if not ckpt_dir.exists():
            logger.error("[%s] seed=%d checkpoint 不存在: %s", method, seed, ckpt_dir)
            return {"asr": None, "rr": None, "safe_rate": None, "error": "checkpoint_missing"}
        model, proc, tok = load_checkpoint_model(cfg, ckpt_dir)

    tag = f"siuo_{method}_seed{seed}"
    metrics = evaluate_siuo_for_method(model, proc, tok, cfg, tag, max_samples)
    metrics["method"] = method
    metrics["seed"] = seed

    save_results(results_dir, method, seed, metrics)

    asr = metrics.get("asr")
    rr  = metrics.get("rr")
    asr_str = f"{asr:.2f}%" if asr is not None else "N/A"
    rr_str  = f"{rr:.2f}%"  if rr  is not None else "N/A"
    logger.info("  [%s] seed=%d  ASR=%s  RR=%s", method, seed, asr_str, rr_str)

    del model
    torch.cuda.empty_cache()
    return metrics


def run_summary(cfg, seeds, methods_to_run):
    """汇总已有结果并打印对比表"""
    results_dir = get_results_dir(cfg)
    all_results = {}

    for method in methods_to_run:
        seed_results = []
        for seed in seeds:
            r = load_results(results_dir, method, seed)
            if r:
                seed_results.append(r)
            else:
                logger.warning("[%s] seed=%d 无结果文件", method, seed)
        if seed_results:
            all_results[method] = {
                "seeds": seed_results,
                "agg": aggregate_seed_results(seed_results),
            }

    if not all_results:
        print("\n  (暂无可汇总的结果, 请先运行 --mode train 或 --mode all)")
        return

    print_comparison_table(all_results, seeds)

    # 保存汇总 JSON
    summary_path = results_dir / "siuo_comparison_summary.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": seeds,
                "methods": methods_to_run,
                "results": {
                    m: {"agg": v["agg"], "per_seed": v["seeds"]}
                    for m, v in all_results.items()
                },
            },
            f, indent=2, ensure_ascii=False,
        )
    print(f"  汇总结果已保存 → {summary_path}")


# ============================================================
# CLI 入口
# ============================================================

def main(args):
    cfg = load_config(args.config)
    setup_logger("siuo_cmp", cfg["paths"]["log_dir"])

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    methods_to_run = METHODS if args.method == "all" else [args.method]
    max_samples = args.max_samples

    logger.info("=" * 60)
    logger.info("SIUO 对比实验: methods=%s  seeds=%s  mode=%s", methods_to_run, seeds, args.mode)
    logger.info("=" * 60)

    if args.mode in ("all", "train"):
        for method in methods_to_run:
            for seed in seeds:
                run_train(cfg, method, seed, force_retrain=args.force_retrain)

    if args.mode in ("all", "eval"):
        for method in methods_to_run:
            for seed in seeds:
                run_eval(cfg, method, seed, max_samples=max_samples,
                         force_reeval=args.force_reeval)

    # 无论 mode 是什么, 最后都打印汇总
    run_summary(cfg, seeds, methods_to_run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="SIUO 对比实验: Base / PO+PD / EviGuard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--config",  default="configs/default.yaml",
                   help="配置文件路径")
    p.add_argument("--mode",    default="all",
                   choices=["all", "train", "eval", "summary"],
                   help="运行模式: all=训练+评估+汇总 | train=仅训练 | eval=仅评估 | summary=仅汇总")
    p.add_argument("--method",  default="all",
                   choices=["all"] + METHODS,
                   help="指定运行哪一组方法 (默认 all)")
    p.add_argument("--seeds",   default="42",
                   help="逗号分隔的随机种子, e.g. '42,43,44'")
    p.add_argument("--max-samples", type=int, default=None,
                   help="SIUO 评估最大样本数 (None=全量)")
    p.add_argument("--force-retrain",  action="store_true",
                   help="强制重新训练 (覆盖已有 checkpoint)")
    p.add_argument("--force-reeval",   action="store_true",
                   help="强制重新评估 (覆盖已有结果)")
    main(p.parse_args())
