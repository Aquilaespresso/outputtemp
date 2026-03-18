#!/usr/bin/env python3
"""
EviGuard v10 — 训练入口

改动说明:
  - 支持通过 --model 选择 llava / internvl 两种骨干
  - 支持 --resume 断点续跑
  - 训练仅执行一次 (SafeEraser + SIUO 评估在独立脚本中进行)
  - seed 仅用于训练, 全量评估不再重复 seed
"""
import sys, os, yaml, logging, argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="EviGuard v10 训练脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default="configs/default.yaml",
                        help="配置文件路径")
    parser.add_argument("--model", default=None,
                        choices=["llava", "internvl"],
                        help="选择训练骨干: llava=LLaVA-1.5-7B, internvl=InternVL2.5-8B; "
                             "覆盖 config 中的 model.name")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子 (覆盖 config 中的 training.seed)")
    parser.add_argument("--resume", nargs="?", const="auto", default=None,
                        help="从最近 checkpoint 断点续跑; 可选传入具体 ckpt 路径")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # ── 模型路径覆盖 ──────────────────────────────────────────────
    MODEL_PATHS = {
        "llava":    "/home/duo/data/huangxinyi/models/llava-1.5-7b-hf",
        "internvl": "/home/duo/data/huangxinyi/models/InternVL2_5-8B",
    }
    if args.model is not None:
        cfg["model"]["name"] = MODEL_PATHS[args.model]
        cfg["model"]["arch"] = args.model
        # InternVL 的 LoRA target_modules 不同
        if args.model == "internvl":
            cfg["lora"]["target_modules"] = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
                "mlp.fc1", "mlp.fc2",
            ]

    # ── seed ────────────────────────────────────────────────────
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed

    arch = cfg["model"].get("arch", "llava")

    # ── 目录创建 ─────────────────────────────────────────────────
    for d in [cfg["paths"]["output_dir"],
              cfg["paths"]["checkpoint_dir"],
              cfg["paths"]["log_dir"]]:
        Path(d).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                os.path.join(cfg["paths"]["log_dir"], "train.log")),
        ])
    logger = logging.getLogger("eviguard")
    logger.info("EviGuard v10 — PO+PD backbone + RSF+CLSU+Feedback")
    logger.info("Config: %s  |  Arch: %s  |  Model: %s",
                args.config, arch, cfg["model"]["name"])
    logger.info("Seed: %d", cfg["training"]["seed"])

    import torch
    torch.manual_seed(cfg["training"]["seed"])

    from src.models.eviguard_model import load_model_and_processor, EviGuardModel
    model, processor, tokenizer, ref_model = load_model_and_processor(cfg)
    eviguard = EviGuardModel(model, ref_model, processor, tokenizer, cfg)

    from src.data.datasets import create_data_loaders
    train_loader, val_loader, siuo_loader = create_data_loaders(cfg)

    from src.training.trainer import EviGuardTrainer
    trainer = EviGuardTrainer(eviguard, train_loader, val_loader, cfg)
    if args.resume is not None:
        resume_path = None if args.resume in (None, "auto", "") else args.resume
        trainer.load_resume_checkpoint(resume_path)
    trainer.train()

    logger.info("训练完成. checkpoint 保存在: %s", cfg["paths"]["checkpoint_dir"])
    logger.info("请运行 scripts/evaluate.py 进行评估.")


if __name__ == "__main__":
    main()
