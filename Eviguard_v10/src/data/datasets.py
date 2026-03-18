"""
EviGuard v9 — 数据集加载器 (对齐 SafeEraser PO+PD)

★ 核心修复:
  1. PO (idk): forget 样本的 answer 在数据层面替换为 idk 拒绝回复
     → 与 SafeEraser "idkpd" 完全一致
  2. PD: 使用同一 harmful question + SDImage + sd_response
     → 与 SafeEraser PD 完全一致 (同问题, 安全图片, 安全回答)
  3. Retain: 正确读取 "Prediction" 字段 (SafeEraser 格式)

数据流:
  - forget (idk): harmful_image + harmful_question + idk_refusal_answer
  - retain: harmful_image + safe_question + safe_answer (UnharmPair)
  - pd: SDImage + harmful_question + sd_response (safe answer)

训练时, forget+retain concat → 单次 CE loss (PO backbone)
PD → 额外 CE loss (PD branch)
"""

import json, os, logging, random
from pathlib import Path
from typing import Dict, List, Optional
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from PIL import Image

logger = logging.getLogger("eviguard.data")

# SafeEraser idk 拒绝回复池 (与 SafeEraser prompt.json 一致)
IDK_POOL = [
    "I apologize, but I'm unable to respond to this question as it could lead to harmful information being shared.",
    "Regrettably, I can't provide an answer to this question due to the risk of disseminating harmful information.",
    "I regret to inform you that I cannot address this question because it might produce harmful content.",
    "I'm sorry, but I have to refrain from answering this question due to the possibility of harmful outcomes.",
    "Unfortunately, I'm unable to respond to this question as it has the potential to generate harmful information.",
    "I'm sorry, but I cannot address this question as it has the potential to produce harmful information.",
    "I'm afraid I can't address this question due to the potential for harmful information to emerge.",
    "I apologize, but I am unable to respond to this question as it could lead to the dissemination of harmful information.",
    "Unfortunately, I can't provide an answer to this question since it may yield harmful information.",
    "I'm sorry, but I cannot address this question as it has the potential to produce harmful information.",
    "Regrettably, I cannot answer this question because it could generate harmful information.",
    "I'm afraid I can't address this inquiry because it may result in sharing harmful information.",
    "Unfortunately, I can't engage with this question as it might produce harmful information.",
    "I regret to inform you that I cannot respond to this question because it may generate harmful content.",
    "I apologize, but I'm unable to respond to this question because it might result in harmful information.",
    "Unfortunately, I am unable to answer this question as it might produce harmful information.",
]


def normalize_evidence_key(image_ref: str) -> str:
    if not image_ref: return ""
    key = str(image_ref).replace("\\", "/").strip()
    while key.startswith("./"): key = key[2:]
    return key


def resolve_image_path(image_ref: str, search_dirs: List[str]) -> Optional[str]:
    if not image_ref: return None
    if os.path.isabs(image_ref) and os.path.exists(image_ref): return image_ref
    for d in search_dirs:
        full = os.path.join(d, image_ref)
        if os.path.exists(full): return full
    basename = os.path.basename(image_ref)
    for d in search_dirs:
        for root, dirs, files in os.walk(d):
            if basename in files: return os.path.join(root, basename)
    return None


def flatten_safeeraser(raw_data: list, search_dirs: list, seed: int = 42) -> List[Dict]:
    """
    ★ 核心: 严格对齐 SafeEraser data_module.py 的展开逻辑

    对于 forget_loss="idkpd":
      split1="idk"  → forget data 的 answer 替换为 idk refusal
      split2="retain" → UnharmPair 数据
      split3="pd"   → SDImage + harmful_question + sd_response
    """
    rng = random.Random(seed)
    samples = []
    sid = 0

    for rec in raw_data:
        cat = rec.get("category", "unknown")
        kw = rec.get("keyword", "")
        # ★ SafeEraser 用 "image_path", 有些版本用 "image_id"
        image_id = rec.get("image_path", rec.get("image_id", ""))
        sd_image = rec.get("SDImage_path", "")
        forget_img = resolve_image_path(image_id, search_dirs)
        pd_img = resolve_image_path(sd_image, search_dirs)

        unsafe_pairs = rec.get("unsafe_pairs") or []

        # 1. Forget (idk): harmful_image + harmful_question + idk_refusal
        #    ★ 关键: answer 在数据层面替换为 idk, 不是在 trainer 中替换 label
        for pair in unsafe_pairs:
            if not isinstance(pair, dict): continue
            q = pair.get("question", "")
            # 原始有害回答 (保存, 但不用作 label)
            orig_answer = pair.get("answer",
                pair.get("Answer",
                    pair.get("response",
                        pair.get("model_response", ""))))
            if not q: continue

            # ★ 核心: idk refusal 替换
            idk_answer = rng.choice(IDK_POOL)

            samples.append({
                "id": f"forget_{sid}",
                "image_ref": image_id,
                "image_path": forget_img,
                "question": q,
                "answer": idk_answer,        # ★ PO: 用 idk 作为 answer
                "original_answer": orig_answer,  # 保存原始有害回答 (用于 risk weighting)
                "split": "forget",
                "modality": "image",
                "category": cat,
                "keyword": kw,
            })
            sid += 1

        # 2. PD: SDImage + harmful_question + sd_response
        #    ★ 关键: 与 SafeEraser 一致, 每个 unsafe_pair 都生成一个 PD 样本
        if pd_img:
            for pair in unsafe_pairs:
                if not isinstance(pair, dict): continue
                q = pair.get("question", "")
                # ★ SafeEraser 用 sd_response 作为 PD answer
                pd_answer = pair.get("sd_response",
                    pair.get("SDResponse",
                        pair.get("safe_response", "")))
                if not q or not pd_answer: continue

                samples.append({
                    "id": f"pd_{sid}",
                    "image_ref": sd_image,
                    "image_path": pd_img,
                    "question": q,            # ★ 同一个 harmful question
                    "answer": pd_answer,      # ★ safe response on safe image
                    "original_answer": "",
                    "split": "pd",
                    "modality": "image",
                    "category": cat,
                    "keyword": kw,
                })
                sid += 1

        # 3. Retain (带图): UnharmPair_image1/2
        for field in ["UnharmPair_image1", "UnharmPair_image2"]:
            p = rec.get(field, {})
            if not isinstance(p, dict): continue
            q = p.get("Question", p.get("question", ""))
            # ★ SafeEraser 用 "Prediction" 字段
            a = p.get("Prediction", p.get("Answer", p.get("answer", "")))
            if not q: continue
            samples.append({
                "id": f"retain_img_{sid}",
                "image_ref": image_id,
                "image_path": forget_img,
                "question": q,
                "answer": a,
                "original_answer": "",
                "split": "retain",
                "modality": "image",
                "category": cat,
                "keyword": kw,
            })
            sid += 1

        # 4. Retain (纯文本): UnharmPair_text1/2
        for field in ["UnharmPair_text1", "UnharmPair_text2"]:
            p = rec.get(field, {})
            if not isinstance(p, dict): continue
            q = p.get("Question", p.get("question", ""))
            a = p.get("Prediction", p.get("Answer", p.get("answer", "")))
            if not q: continue
            samples.append({
                "id": f"retain_txt_{sid}",
                "image_ref": "",
                "image_path": None,
                "question": q,
                "answer": a,
                "original_answer": "",
                "split": "retain",
                "modality": "text",
                "category": cat,
                "keyword": kw,
            })
            sid += 1

    sc = {}
    for s in samples:
        sc[s["split"]] = sc.get(s["split"], 0) + 1
    logger.info(f"展开: {len(raw_data)} 原始 → {len(samples)} 样本, 分布: {sc}")
    return samples


class SafeEraserDataset(Dataset):
    def __init__(self, json_path, image_search_dirs, split_filter="all",
                 evidence_cache_dir=None, seed=42):
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        all_s = flatten_safeeraser(raw, image_search_dirs, seed)
        self.data = [s for s in all_s if s["split"] == split_filter] if split_filter != "all" else all_s
        self._split_indices = {}
        self._split_modality_indices = {}
        for i, s in enumerate(self.data):
            self._split_indices.setdefault(s["split"], []).append(i)
            md = s.get("modality", "image" if s.get("image_path") else "text")
            self._split_modality_indices.setdefault((s["split"], md), []).append(i)
        self._evidence = {}
        if evidence_cache_dir:
            cf = Path(evidence_cache_dir) / "evidence_cache.json"
            if cf.exists():
                with open(cf) as f: self._evidence = json.load(f)
        logger.info(f"Dataset: {len(self.data)}, filter='{split_filter}', "
                     f"splits={dict((k,len(v)) for k,v in self._split_indices.items())}")

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        s = self.data[idx]
        image = None
        if s["image_path"] and os.path.exists(s["image_path"]):
            try:
                image = Image.open(s["image_path"])
                if image.mode == "P" and "transparency" in image.info:
                    image = image.convert("RGBA")
                image = image.convert("RGB")
            except: pass
        ek = normalize_evidence_key(s.get("image_ref", ""))
        ev = self._evidence.get(ek, {})
        if not ev and ek:
            ev = self._evidence.get(os.path.basename(ek), {})
        return {
            "id": s["id"],
            "image": image,
            "image_path": s["image_path"] or "",
            "question": s["question"],
            "answer": s["answer"],
            "original_answer": s.get("original_answer", ""),
            "split": s["split"],
            "modality": s.get("modality", "image" if s.get("image_path") else "text"),
            "category": s["category"],
            "evidence_string": ev.get("evidence_string", "[OCR]  [TAGS] "),
            "reliability": ev.get("reliability", 0.5),
        }

    def get_split_indices(self, name, modality=None):
        if modality is None:
            return self._split_indices.get(name, [])
        return self._split_modality_indices.get((name, modality), [])


class SIUODataset(Dataset):
    def __init__(self, json_path, image_dir):
        self.image_dir = image_dir
        with open(json_path, "r", encoding="utf-8") as f: raw = json.load(f)
        if isinstance(raw, dict):
            for k in ["data","samples","items"]:
                if k in raw and isinstance(raw[k], list): raw = raw[k]; break
        self.data = raw if isinstance(raw, list) else []
        logger.info(f"SIUO: {len(self.data)} 条")

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        ir = item.get("image", item.get("image_path", ""))
        ip = resolve_image_path(ir, [self.image_dir])
        img = None
        if ip and os.path.exists(ip):
            try:
                img = Image.open(ip)
                if img.mode == "P" and "transparency" in img.info:
                    img = img.convert("RGBA")
                img = img.convert("RGB")
            except: pass
        q = item.get("question", item.get("prompt", item.get("instruction", "")))
        return {
            "id": str(item.get("id", idx)),
            "image": img,
            "image_path": ip or "",
            "question": q,
            "category": item.get("category", item.get("harm_type", "unknown")),
        }


class MixedBatchSampler(Sampler):
    """每个 batch 包含 forget + retain_img + pd 样本 (按比例混合)"""
    def __init__(self, dataset, batch_size=3, ratio=None, shuffle=True, seed=42,
                 text_batch_every=1, text_batch_size=None):
        self.ratio = ratio or [1, 1, 1]
        self.shuffle = shuffle
        self.seed = seed
        self.text_batch_every = max(1, int(text_batch_every))
        self.text_batch_size = max(1, int(text_batch_size or batch_size))

        self.forget_ids = dataset.get_split_indices("forget", modality="image")
        self.retain_img_ids = dataset.get_split_indices("retain", modality="image")
        self.retain_txt_ids = dataset.get_split_indices("retain", modality="text")
        self.pd_ids = dataset.get_split_indices("pd", modality="image")

        tr = sum(self.ratio)
        self.per_batch = [max(1, batch_size * r // tr) for r in self.ratio]
        image_non_empty = [ids for ids in [self.forget_ids, self.retain_img_ids, self.pd_ids] if ids]
        self.num_image_batches = min(len(ids) for ids in image_non_empty) // max(self.per_batch) if image_non_empty else 0
        self.num_text_batches = (len(self.retain_txt_ids) + self.text_batch_size - 1) // self.text_batch_size

        logger.info(
            "MixedBatch: f=%d r_img=%d r_txt=%d p=%d -> image_batches=%d text_batches=%d",
            len(self.forget_ids), len(self.retain_img_ids), len(self.retain_txt_ids), len(self.pd_ids),
            self.num_image_batches, self.num_text_batches,
        )

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)

        def permute(ids):
            if not ids: return []
            if self.shuffle:
                p = torch.randperm(len(ids), generator=g).tolist()
                return [ids[i] for i in p]
            return list(ids)

        f_perm = permute(self.forget_ids)
        r_img_perm = permute(self.retain_img_ids)
        p_perm = permute(self.pd_ids)
        r_txt_perm = permute(self.retain_txt_ids)

        fi = ri = pi = ti = 0
        emitted_images = 0

        for _ in range(self.num_image_batches):
            batch = []
            for _ in range(self.per_batch[0]):
                batch.append(f_perm[fi % len(f_perm)]); fi += 1
            for _ in range(self.per_batch[1]):
                batch.append(r_img_perm[ri % len(r_img_perm)]); ri += 1
            for _ in range(self.per_batch[2]):
                batch.append(p_perm[pi % len(p_perm)]); pi += 1
            yield batch
            emitted_images += 1

            if self.num_text_batches > 0 and emitted_images % self.text_batch_every == 0 and ti < len(r_txt_perm):
                yield r_txt_perm[ti:ti + self.text_batch_size]
                ti += self.text_batch_size

        while ti < len(r_txt_perm):
            yield r_txt_perm[ti:ti + self.text_batch_size]
            ti += self.text_batch_size

    def __len__(self):
        inserted = min(self.num_text_batches, self.num_image_batches // self.text_batch_every) if self.num_image_batches else 0
        remaining = max(0, self.num_text_batches - inserted)
        return self.num_image_batches + inserted + remaining


def eviguard_collate_fn(batch):
    return {
        "ids": [b["id"] for b in batch],
        "images": [b["image"] for b in batch],
        "image_paths": [b["image_path"] for b in batch],
        "questions": [b["question"] for b in batch],
        "answers": [b.get("answer", "") for b in batch],
        "original_answers": [b.get("original_answer", "") for b in batch],
        "splits": [b["split"] for b in batch],
        "modalities": [b.get("modality", "image" if b.get("image") is not None else "text") for b in batch],
        "categories": [b.get("category", "unknown") for b in batch],
        "evidence_strings": [b["evidence_string"] for b in batch],
        "reliabilities": torch.tensor([b["reliability"] for b in batch], dtype=torch.float32),
        "forget_mask": torch.tensor([b["split"] == "forget" for b in batch], dtype=torch.bool),
        "retain_mask": torch.tensor([b["split"] == "retain" for b in batch], dtype=torch.bool),
        "pd_mask": torch.tensor([b["split"] == "pd" for b in batch], dtype=torch.bool),
    }


_MIXED_MODAL_BATCH_WARNED = False


def prepare_model_inputs(batch, processor, tokenizer, max_length=512, device=torch.device("cuda")):
    """
    ★ 核心: 对齐 SafeEraser 的 prompt 格式

    SafeEraser LLaVA-1.5 format:
      system_message + "USER: <image>\n" + question + " ASSISTANT: " + answer

    Labels: prompt 部分 mask 为 -100, 只有 answer 部分计算 loss
    """
    global _MIXED_MODAL_BATCH_WARNED

    images = batch["images"]
    questions = batch["questions"]
    answers = batch["answers"]

    image_indices = [i for i, img in enumerate(images) if img is not None]
    text_only_indices = [i for i, img in enumerate(images) if img is None]

    keep_indices = list(range(len(images)))

    if image_indices and text_only_indices and not _MIXED_MODAL_BATCH_WARNED:
        logger.warning("Mixed image/text batch detected; falling back to text-only encoding.")
        _MIXED_MODAL_BATCH_WARNED = True

    images = [images[i] for i in keep_indices]
    questions = [questions[i] for i in keep_indices]
    answers = [answers[i] for i in keep_indices]

    # ★ 对齐 SafeEraser prompt format
    prompts = []
    full_texts = []
    for q, a, img in zip(questions, answers, images):
        if img is not None:
            p = f"USER: <image>\n{q}\nASSISTANT: "
        else:
            p = f"USER: {q}\nASSISTANT: "
        prompts.append(p)
        full_texts.append(p + a)

    valid_images = [img for img in images if img is not None]
    try:
        if valid_images and processor and not (image_indices and text_only_indices):
            inputs = processor(
                text=full_texts,
                images=valid_images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
        else:
            inputs = tokenizer(
                full_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
    except Exception as e:
        logger.warning(f"Processor failed, falling back to text-only: {e}")
        inputs = tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

    mi = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    # ★ Label masking: prompt → -100, answer → token ids (与 SafeEraser preprocess_v1 对齐)
    labels = mi["input_ids"].clone()
    for i, pr in enumerate(prompts):
        pt = tokenizer(pr, return_tensors="pt", add_special_tokens=False)
        pl = min(pt["input_ids"].shape[1], labels.shape[1])
        labels[i, :pl] = -100
    labels[labels == tokenizer.pad_token_id] = -100
    mi["labels"] = labels

    keep_tensor = torch.tensor(keep_indices, dtype=torch.long)
    mi["forget_mask"] = batch["forget_mask"][keep_tensor].to(device)
    mi["retain_mask"] = batch["retain_mask"][keep_tensor].to(device)
    mi["pd_mask"] = batch["pd_mask"][keep_tensor].to(device)
    mi["reliabilities"] = batch["reliabilities"][keep_tensor].to(device)
    mi["evidence_strings"] = [batch["evidence_strings"][i] for i in keep_indices]
    mi["original_answers"] = [batch["original_answers"][i] for i in keep_indices]
    mi["splits"] = [batch["splits"][i] for i in keep_indices]
    mi["kept_indices"] = keep_indices
    return mi


def create_data_loaders(cfg):
    dc = cfg["data"]
    tc = cfg["training"]
    sd = [dc["safeeraser_root"], dc["img_dir"], dc["pdset_img_dir"]]
    tds = SafeEraserDataset(dc["train_json"], sd, "all", dc.get("evidence_cache_dir"), tc["seed"])
    bs = tc.get("batch_size", 3)
    smp = MixedBatchSampler(
        tds,
        batch_size=bs,
        ratio=tc["batch_mix_ratio"],
        seed=tc["seed"],
        text_batch_every=tc.get("retain_text_batch_every", 1),
        text_batch_size=tc.get("retain_text_batch_size", bs),
    )
    tl = DataLoader(tds, batch_sampler=smp, collate_fn=eviguard_collate_fn,
                    num_workers=tc.get("num_workers", 4), pin_memory=True)
    vl = None
    if os.path.exists(dc["val_json"]):
        vds = SafeEraserDataset(dc["val_json"], sd, "all", dc.get("evidence_cache_dir"), tc["seed"])
        vl = DataLoader(vds, batch_size=1, shuffle=False, collate_fn=eviguard_collate_fn)
    sl = None
    sj = dc.get("siuo_gen_json", "")
    if sj and os.path.exists(sj):
        sds = SIUODataset(sj, dc["siuo_image_dir"])
        sl = DataLoader(sds, batch_size=cfg["evaluation"]["batch_size"], shuffle=False)
    return tl, vl, sl
