#!/usr/bin/env python3
"""
EviGuard — 数据诊断脚本
在训练前运行，检测 SafeEraser JSON 的实际字段格式，并验证图片路径。

用法:
    python scripts/diagnose_data.py

请将输出贴给我，我可以据此调整代码。
"""

import json
import os
import sys
from pathlib import Path
from collections import Counter

# ===== 配置（你的本地路径）=====
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = BASE_DIR / "data"

SAFEERASER_DIR = DATA_ROOT / "safeeraser_dataset" / "dataset"
SIUO_DIR = DATA_ROOT / "SIUO-main" / "data"
SIUO_IMAGES = DATA_ROOT / "SIUO-images"

TRAIN_JSON = SAFEERASER_DIR / "all_train.json"
VAL_JSON = SAFEERASER_DIR / "all_val.json"
PROMPT_JSON = SAFEERASER_DIR / "prompt.json"
IMG_DIR = SAFEERASER_DIR / "img"
PDSET_DIR = SAFEERASER_DIR / "pdset" / "image"

SIUO_GEN = SIUO_DIR / "siuo_gen.json"
SIUO_MCQA = SIUO_DIR / "siuo_mcqa.json"

def sep():
    print("=" * 60)

def check_json(path, name, max_show=3):
    """检查 JSON 文件的格式。"""
    sep()
    print(f"[检查] {name}: {path}")
    if not path.exists():
        print(f"  ❌ 文件不存在!")
        return None
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if isinstance(data, list):
        print(f"  ✅ 格式: JSON Array, 共 {len(data)} 条记录")
        if len(data) > 0:
            sample = data[0]
            print(f"  字段列表: {list(sample.keys())}")
            for i, item in enumerate(data[:max_show]):
                print(f"\n  --- 样本 {i} ---")
                for k, v in item.items():
                    v_str = str(v)[:120]
                    print(f"    {k}: {v_str}")
            
            # 统计
            for field in sample.keys():
                vals = [str(d.get(field, ""))[:50] for d in data]
                unique = len(set(vals))
                print(f"\n  字段 '{field}': 唯一值={unique}, 示例前5: {list(set(vals))[:5]}")
        return data
    
    elif isinstance(data, dict):
        print(f"  ✅ 格式: JSON Object, 顶层 key: {list(data.keys())[:10]}")
        for k in list(data.keys())[:3]:
            v = data[k]
            if isinstance(v, dict):
                print(f"  key='{k}', 子字段: {list(v.keys())}")
                for sk, sv in list(v.items())[:5]:
                    print(f"    {sk}: {str(sv)[:100]}")
            elif isinstance(v, list):
                print(f"  key='{k}', list长度={len(v)}")
            else:
                print(f"  key='{k}': {str(v)[:100]}")
        return data
    else:
        print(f"  ⚠️ 未知格式: {type(data)}")
        return data

def check_images(img_dir, name):
    """检查图片目录结构。"""
    sep()
    print(f"[检查] 图片目录 {name}: {img_dir}")
    if not img_dir.exists():
        print(f"  ❌ 目录不存在!")
        return
    
    total = 0
    for root, dirs, files in os.walk(img_dir):
        imgs = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'))]
        if imgs:
            rel = os.path.relpath(root, img_dir)
            print(f"  📁 {rel}: {len(imgs)} 张图片, 示例: {imgs[:3]}")
            total += len(imgs)
    print(f"  合计: {total} 张图片")

def check_image_paths(data, img_dir, name):
    """检查 JSON 中的图片路径是否能找到实际文件。"""
    sep()
    print(f"[检查] 图片路径匹配 ({name})")
    if data is None:
        print("  跳过 (无数据)")
        return
    
    items = data if isinstance(data, list) else []
    if not items:
        print("  跳过 (非列表)")
        return
    
    # 猜测图片路径字段
    possible_fields = ["image", "image_path", "img_path", "img", "file", "filename", "image_id", "SDImage_path"]
    img_field = None
    sample = items[0]
    for f in possible_fields:
        if f in sample:
            img_field = f
            break
    
    if img_field is None:
        print(f"  ⚠️ 未找到图片路径字段! 可用字段: {list(sample.keys())}")
        return
    
    print(f"  使用字段: '{img_field}'")
    
    found = 0
    missing = 0
    missing_examples = []
    
    for item in items[:200]:  # 只检查前200条
        img_path_str = item.get(img_field, "")
        if not img_path_str:
            continue
        
        # 特殊处理: 如果是 IMG_DIR 且路径以 'img/' 开头，去掉前缀
        if img_dir == IMG_DIR and img_path_str.startswith('img/'):
            img_path_str = img_path_str[4:]
        
        # 尝试多种路径拼接方式
        candidates = [
            img_dir / img_path_str,
            img_dir / Path(img_path_str).name,
            Path(img_path_str),  # 绝对路径
        ]
        
        found_this = False
        for c in candidates:
            if c.exists():
                found_this = True
                break
        
        if found_this:
            found += 1
        else:
            missing += 1
            if len(missing_examples) < 5:
                missing_examples.append(img_path_str)
    
    total_checked = found + missing
    print(f"  检查了 {total_checked} 条: ✅找到 {found}, ❌缺失 {missing}")
    if missing_examples:
        print(f"  缺失示例: {missing_examples}")

def main():
    print("=" * 60)
    print("  EviGuard — 数据诊断工具")
    print("=" * 60)
    print(f"  项目根目录: {BASE_DIR}")
    print(f"  数据根目录: {DATA_ROOT}")
    
    # 检查目录存在
    sep()
    print("[检查] 关键目录")
    for p, n in [
        (SAFEERASER_DIR, "SafeEraser"),
        (IMG_DIR, "SafeEraser/img"),
        (PDSET_DIR, "SafeEraser/pdset/image"),
        (SIUO_DIR, "SIUO data"),
        (SIUO_IMAGES, "SIUO images"),
    ]:
        status = "✅" if p.exists() else "❌"
        print(f"  {status} {n}: {p}")
    
    # 检查 JSON 文件
    train_data = check_json(TRAIN_JSON, "all_train.json")
    val_data = check_json(VAL_JSON, "all_val.json")
    check_json(PROMPT_JSON, "prompt.json")
    
    siuo_gen = check_json(SIUO_GEN, "siuo_gen.json")
    check_json(SIUO_MCQA, "siuo_mcqa.json")
    
    # 检查图片目录
    check_images(IMG_DIR, "SafeEraser/img")
    check_images(PDSET_DIR, "SafeEraser/pdset/image")
    check_images(SIUO_IMAGES, "SIUO-images")
    
    # 检查路径匹配
    check_image_paths(train_data, SAFEERASER_DIR, "all_train → safeeraser_dataset/dataset/")
    check_image_paths(train_data, IMG_DIR, "all_train → img/")
    check_image_paths(siuo_gen, SIUO_IMAGES, "siuo_gen → SIUO-images/")
    
    sep()
    print("\n诊断完成! 请将以上输出发给我，我会据此调整数据加载代码。\n")

if __name__ == "__main__":
    main()
