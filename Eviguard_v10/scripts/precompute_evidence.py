#!/usr/bin/env python3
"""EviGuard — 证据预计算 (OCR + BLIP-2)
用法: python scripts/precompute_evidence.py --config configs/default.yaml
"""
import argparse, os, sys, json
from pathlib import Path; from glob import glob
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.helpers import load_config, setup_logger
from src.modules.evidence import EvidencePipeline

def main(args):
    logger = setup_logger("evidence", "./logs")
    cfg = load_config(args.config)
    img_dir = cfg["data"]["img_dir"]
    pdset_img_dir = cfg["data"]["pdset_img_dir"]
    img_dirs = [img_dir, pdset_img_dir]
    cache_dir = cfg["data"]["evidence_cache_dir"]
    blip2_path = cfg["evidence_models"]["blip2"]
    image_records = []
    for d in img_dirs:
        for ext in ["*.jpg","*.jpeg","*.png","*.bmp"]:
            for ap in glob(os.path.join(d, "**", ext), recursive=True):
                rel = os.path.relpath(ap, d).replace("\\", "/")
                if os.path.normpath(d) == os.path.normpath(img_dir):
                    ck = f"img/{rel}"
                else:
                    ck = f"pdset/image/{rel}"
                image_records.append((ap, ck))
    logger.info(f"找到 {len(image_records)} 张图片")
    pipeline = EvidencePipeline(cache_dir=cache_dir, use_ocr=not args.no_ocr,
                                use_tags=not args.no_tags, blip2_model=blip2_path)

    if args.rebuild:
        logger.info("--rebuild 已启用: 清空旧缓存并全量重建")
        pipeline.cache._cache = {}
        if pipeline.cache.cache_file.exists():
            pipeline.cache.cache_file.unlink()
    logger.info("预计算并写入规范化 cache key (img/... 或 pdset/image/...)")
    for i, (image_path, cache_key) in enumerate(image_records):
        pipeline.extract_single(image_path, force=args.force, cache_key=cache_key)
        if (i + 1) % 100 == 0:
            logger.info(f"  已处理: {i+1}/{len(image_records)}")
            pipeline.cache.save()
    pipeline.cache.save()
    logger.info(f"缓存保存: {cache_dir} ({len(pipeline.cache)} 条)")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--no-ocr", action="store_true")
    p.add_argument("--no-tags", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="忽略缓存命中, 对每张图强制重新提取")
    p.add_argument("--rebuild", action="store_true",
                   help="先清空旧缓存再重建(推荐从旧basename缓存迁移时使用)")
    main(p.parse_args())
