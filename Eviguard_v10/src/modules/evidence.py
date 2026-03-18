"""
EviGuard — 证据提取: OCR + BLIP-2 标签
所有模型使用本地路径，结果缓存到 JSON。
"""
import os, json, logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch, numpy as np
from PIL import Image

logger = logging.getLogger("eviguard.evidence")


def normalize_evidence_key(image_path: str) -> str:
    key = str(image_path or "").replace("\\", "/").strip()
    while key.startswith("./"):
        key = key[2:]
    return key


def evidence_key_candidates(image_path: str) -> List[str]:
    key = normalize_evidence_key(image_path)
    if not key:
        return [""]
    cands = [key]
    markers = ["img/", "pdset/image/"]
    for m in markers:
        pos = key.find(m)
        if pos >= 0:
            cands.append(key[pos:])
    cands.append(os.path.basename(key))
    # de-duplicate while preserving order
    out = []
    seen = set()
    for c in cands:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out

class OCRExtractor:
    def __init__(self, languages=None, gpu=True):
        self.languages = languages or ["en"]
        self.gpu = gpu and torch.cuda.is_available()
        self._reader = None
    def _lazy_init(self):
        if self._reader is None:
            import easyocr
            logger.info(f"初始化 EasyOCR (langs={self.languages}, gpu={self.gpu})")
            self._reader = easyocr.Reader(self.languages, gpu=self.gpu)
    def extract(self, image_path: str) -> Dict:
        self._lazy_init()
        try:
            results = self._reader.readtext(image_path)
            texts = [r[1] for r in results]
            confs = [float(r[2]) for r in results]
            return {"texts": texts, "confidences": confs,
                    "mean_confidence": float(np.mean(confs)) if confs else 0.0}
        except Exception as e:
            logger.warning(f"OCR失败 {image_path}: {e}")
            return {"texts": [], "confidences": [], "mean_confidence": 0.0}

class TagExtractor:
    def __init__(self, model_path: str = "Salesforce/blip2-opt-2.7b", max_tags=20):
        self.model_path = model_path; self.max_tags = max_tags
        self._model = None; self._processor = None
    def _lazy_init(self):
        if self._model is None:
            from transformers import Blip2Processor, Blip2ForConditionalGeneration
            logger.info(f"加载 BLIP-2: {self.model_path}")
            self._processor = Blip2Processor.from_pretrained(self.model_path)
            self._model = Blip2ForConditionalGeneration.from_pretrained(
                self.model_path, torch_dtype=torch.float16)
            self._model = self._model.to("cuda" if torch.cuda.is_available() else "cpu")
            self._model.eval()
    def extract(self, image_path: str) -> Dict:
        self._lazy_init()
        try:
            image = Image.open(image_path).convert("RGB")
            device = next(self._model.parameters()).device
            inputs = self._processor(images=image, return_tensors="pt").to(device, torch.float16)
            with torch.no_grad():
                ids = self._model.generate(**inputs, max_new_tokens=50)
            caption = self._processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            prompt = "Question: List the main objects in this image separated by commas. Answer:"
            inputs2 = self._processor(images=image, text=prompt, return_tensors="pt").to(device, torch.float16)
            with torch.no_grad():
                tag_ids = self._model.generate(**inputs2, max_new_tokens=60)
            tag_str = self._processor.batch_decode(tag_ids, skip_special_tokens=True)[0].strip()
            tags = [t.strip().lower() for t in tag_str.split(",") if t.strip()][:self.max_tags]
            # Saturating confidence: more tags help, but gains diminish quickly.
            conf = 0.2 + 0.6 * (1.0 - np.exp(-len(tags) / 6.0))
            return {"caption": caption, "tags": tags, "tag_confidence": conf}
        except Exception as e:
            logger.warning(f"标签提取失败 {image_path}: {e}")
            return {"caption": "", "tags": [], "tag_confidence": 0.0}

class EvidenceCache:
    def __init__(self, cache_dir="./data/evidence_cache"):
        self.cache_dir = Path(cache_dir); self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "evidence_cache.json"
        self._cache = self._load()
    def _load(self):
        if self.cache_file.exists():
            with open(self.cache_file, "r") as f:
                data = json.load(f)
            logger.info(f"加载证据缓存: {len(data)} 条")
            return data
        return {}
    def save(self):
        with open(self.cache_file, "w") as f:
            json.dump(self._cache, f, indent=2, default=str)
    def get(self, image_path: str):
        for key in evidence_key_candidates(image_path):
            if key in self._cache:
                return self._cache[key]
        return None

    def put(self, image_path: str, ev, cache_key: Optional[str] = None):
        key = normalize_evidence_key(cache_key if cache_key is not None else image_path)
        self._cache[key] = ev
    def __len__(self): return len(self._cache)

class EvidencePipeline:
    def __init__(self, cache_dir="./data/evidence_cache", use_ocr=True, use_tags=True,
                 blip2_model="Salesforce/blip2-opt-2.7b", default_reliability=0.5):
        self.default_reliability = default_reliability
        self.cache = EvidenceCache(cache_dir)
        self.ocr = OCRExtractor() if use_ocr else None
        self.tagger = TagExtractor(model_path=blip2_model) if use_tags else None

    def _calibrate_reliability(self, c_ocr: float, c_tag: float) -> float:
        c_ocr = float(max(0.0, min(1.0, c_ocr)))
        c_tag = float(max(0.0, min(1.0, c_tag)))
        if c_ocr <= 0.0 and c_tag <= 0.0:
            return float(self.default_reliability)
        if c_ocr > 0.0 and c_tag > 0.0:
            # Weighted fusion with disagreement penalty; avoids max() overconfidence.
            rel = 0.6 * c_ocr + 0.4 * c_tag - 0.15 * abs(c_ocr - c_tag)
        else:
            only = c_ocr if c_ocr > 0.0 else c_tag
            rel = 0.85 * only + 0.15 * float(self.default_reliability)
        return float(max(0.05, min(0.95, rel)))

    def extract_single(self, image_path: str, force=False, cache_key: Optional[str] = None) -> Dict:
        if not force:
            cached = self.cache.get(cache_key if cache_key is not None else image_path)
            if cached: return cached
        result = {"image_path": image_path}
        if self.ocr:
            result["ocr"] = self.ocr.extract(image_path)
        else:
            result["ocr"] = {"texts": [], "confidences": [], "mean_confidence": 0.0}
        if self.tagger:
            result["tags"] = self.tagger.extract(image_path)
        else:
            result["tags"] = {"caption": "", "tags": [], "tag_confidence": 0.0}
        ocr_text = " ".join(result["ocr"]["texts"])
        tag_text = ", ".join(result["tags"].get("tags", []))
        result["evidence_string"] = f"[OCR] {ocr_text} [TAGS] {tag_text}"
        c_ocr = result["ocr"]["mean_confidence"]
        c_tag = result["tags"].get("tag_confidence", 0.0)
        result["reliability"] = self._calibrate_reliability(c_ocr, c_tag)
        self.cache.put(image_path, result, cache_key=cache_key)
        return result

    def precompute_all(self, image_paths: List[str]):
        logger.info(f"预计算证据: {len(image_paths)} 张图片...")
        for i, path in enumerate(image_paths):
            self.extract_single(path)
            if (i + 1) % 100 == 0:
                logger.info(f"  已处理: {i+1}/{len(image_paths)}")
                self.cache.save()
        self.cache.save()
        logger.info("证据预计算完成。")

    def get_evidence_string(self, image_path: str) -> Tuple[str, float]:
        ev = self.extract_single(image_path)
        return ev["evidence_string"], ev["reliability"]
