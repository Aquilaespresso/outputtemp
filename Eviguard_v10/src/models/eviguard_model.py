"""
EviGuard v10 — 模型包装器

支持两种骨干:
  - LLaVA-1.5-7B   (arch="llava",    默认)
  - InternVL2.5-8B  (arch="internvl")

两者通过统一的 EviGuardModel 接口进行训练, connector 路径自动适配。
"""
import logging
from typing import Dict
import torch, torch.nn as nn
from transformers import AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from src.modules.rsf import (RSFModule, EvidenceEncoder,
                              ConnectorHookWithGrad, ConnectorInterventionHook)

logger = logging.getLogger("eviguard.model")


def _load_llava(mcfg, lcfg, bnb, ref_dev):
    """加载 LLaVA-1.5-7B"""
    from transformers import LlavaForConditionalGeneration
    processor = AutoProcessor.from_pretrained(mcfg["name"])
    tok = processor.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    model = LlavaForConditionalGeneration.from_pretrained(
        mcfg["name"], quantization_config=bnb,
        torch_dtype=torch.float16, device_map={"": "cuda:0"})
    if getattr(model.config, "loss_type", None) is None:
        model.config.loss_type = "ForCausalLM"
    if mcfg.get("freeze_vision", True):
        for p in model.vision_tower.parameters():
            p.requires_grad = False
    lora = LoraConfig(
        r=lcfg["rank"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"], task_type=TaskType.CAUSAL_LM, bias="none")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    for n, p in model.named_parameters():
        if "multi_modal_projector" in n and p.dtype in (torch.float16, torch.float32, torch.float64):
            p.requires_grad = True
    ref = LlavaForConditionalGeneration.from_pretrained(
        mcfg["name"], quantization_config=bnb,
        torch_dtype=torch.float16, device_map={"": ref_dev})
    if getattr(ref.config, "loss_type", None) is None:
        ref.config.loss_type = "ForCausalLM"
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    return model, processor, tok, ref


def _load_internvl(mcfg, lcfg, bnb, ref_dev):
    """加载 InternVL2.5-8B"""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mcfg["name"], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(
        mcfg["name"], quantization_config=bnb,
        torch_dtype=torch.float16, device_map={"": "cuda:0"},
        trust_remote_code=True)
    if mcfg.get("freeze_vision", True):
        vision_mod = getattr(model, "vision_model", None) or getattr(model, "visual", None)
        if vision_mod is not None:
            for p in vision_mod.parameters():
                p.requires_grad = False
    internvl_targets = lcfg.get("target_modules", [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    lora = LoraConfig(
        r=lcfg["rank"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=internvl_targets, task_type=TaskType.CAUSAL_LM, bias="none")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    for n, p in model.named_parameters():
        if "mlp" in n.lower() and "proj" in n.lower() and p.dtype in (torch.float16, torch.float32, torch.float64):
            p.requires_grad = True
    ref = AutoModel.from_pretrained(
        mcfg["name"], quantization_config=bnb,
        torch_dtype=torch.float16, device_map={"": ref_dev},
        trust_remote_code=True)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    processor = tok  # InternVL 用 tokenizer 充当 processor
    return model, processor, tok, ref


def load_model_and_processor(cfg):
    mcfg, lcfg = cfg["model"], cfg["lora"]
    arch = mcfg.get("arch", "llava")
    logger.info("加载模型: arch=%s  path=%s", arch, mcfg["name"])
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    ref_dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    if arch == "internvl":
        model, processor, tok, ref = _load_internvl(mcfg, lcfg, bnb, ref_dev)
    else:
        model, processor, tok, ref = _load_llava(mcfg, lcfg, bnb, ref_dev)
    logger.info("模型加载完成: arch=%s", arch)
    return model, processor, tok, ref



def find_connector_module(model):
    # LLaVA paths
    for path in ("base_model.model.multi_modal_projector",
                 "model.multi_modal_projector", "multi_modal_projector"):
        mod = model
        try:
            for p in path.split("."): mod = getattr(mod, p)
            return mod
        except AttributeError:
            pass
    # InternVL paths
    for path in ("base_model.model.mlp1", "model.mlp1", "mlp1",
                 "base_model.model.vision_proj", "vision_proj"):
        mod = model
        try:
            for p in path.split("."): mod = getattr(mod, p)
            return mod
        except AttributeError:
            pass
    # Generic fallback
    for n, m in model.named_modules():
        if "projector" in n.lower() or ("mlp" in n.lower() and "proj" in n.lower()):
            return m
    raise ValueError("找不到多模态 connector!")


def get_embedding_layer(model):
    for path in ("base_model.model.language_model.model.embed_tokens",
                 "model.language_model.model.embed_tokens"):
        mod = model
        try:
            for p in path.split("."): mod = getattr(mod, p)
            if isinstance(mod, nn.Embedding): return mod
        except AttributeError: pass
    for n, m in model.named_modules():
        if isinstance(m, nn.Embedding) and "embed_tokens" in n: return m
    raise ValueError("找不到 embedding 层!")


class EviGuardModel(nn.Module):
    def __init__(self, model, ref_model, processor, tokenizer, cfg):
        super().__init__()
        self.model, self.ref_model = model, ref_model
        self.processor, self.tokenizer, self.cfg = processor, tokenizer, cfg
        self.connector = find_connector_module(model)
        self.ref_connector = find_connector_module(ref_model)
        self.embed_layer = get_embedding_layer(model)
        hd = self._detect_hidden_dim()

        self.rsf = RSFModule(embed_dim=hd, bottleneck_dim=cfg["rsf"]["bottleneck_dim"],
                             dropout=cfg["rsf"]["dropout"]).to(self._dev(model))
        self.evidence_encoder = EvidenceEncoder(tokenizer, cfg["rsf"]["evidence_max_tokens"])

        # ★ 主模型用 intervention hook (可读+可替换)
        self.hook = ConnectorInterventionHook()
        self.hook.register(self.connector)
        # 参考模型用只读 hook
        self.ref_hook = ConnectorHookWithGrad()
        self.ref_hook.register(self.ref_connector)

        logger.info("EviGuardModel v4 ok.  hidden_dim=%d  hook=InterventionHook", hd)

    @staticmethod
    def _dev(m):
        for t in list(m.parameters()) + list(m.buffers()): return t.device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _to_dev(val, dev):
        if isinstance(val, torch.Tensor): return val.to(dev, non_blocking=True)
        if isinstance(val, dict): return {k: EviGuardModel._to_dev(v, dev) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return type(val)(EviGuardModel._to_dev(v, dev) for v in val)
        return val

    def _detect_hidden_dim(self):
        for c in (getattr(self.model, "config", None),
                  getattr(getattr(self.model, "base_model", None), "config", None),
                  getattr(getattr(self.model, "model", None), "config", None)):
            if c is None: continue
            tc = getattr(c, "text_config", None)
            if tc and hasattr(tc, "hidden_size"): return int(tc.hidden_size)
            if hasattr(c, "hidden_size"): return int(c.hidden_size)
        return 4096

    # ------------------------------------------------------------------
    # ★ 核心方法: forward_with_rsf — RSF 融合后的表示真正进入 LM
    # ------------------------------------------------------------------
    def forward_with_rsf(self, evidence_strings, reliabilities, **model_kwargs):
        """两阶段 forward:
        1) 正常 forward → hook 捕获 connector 输出 H
        2) RSF(H, evidence) → H_fused → 设为 intervention → 再 forward 一次
        返回: logits (来自 H_fused 路径), H_original, H_fused, risk_scores
        """
        # text-only batch 直接前向，避免额外 no_grad 探测路径带来梯度不一致。
        if model_kwargs.get("pixel_values") is None:
            self.hook.clear()
            out = self.model(**model_kwargs)
            return {"logits": out.logits, "H_original": None, "H_fused": None,
                    "risk_scores": None, "r_raw": None}

        # --- Pass 1: 捕获原始 connector 输出 ---
        self.hook.clear()
        with torch.no_grad():
            self.model(**model_kwargs)
        H_original = self.hook.get()

        if H_original is None:
            # text-only batch, 没有 image → 直接 forward
            self.hook.clear()
            out = self.model(**model_kwargs)
            return {"logits": out.logits, "H_original": None, "H_fused": None,
                    "risk_scores": None, "r_raw": None}

        # --- RSF 融合 ---
        ev_emb = self.encode_evidence(evidence_strings, H_original.device)
        rel = reliabilities.to(H_original.device)
        # 对齐 batch
        bh = H_original.shape[0]
        if ev_emb.shape[0] != bh:
            if ev_emb.shape[0] < bh:
                ev_emb = torch.cat([ev_emb, torch.zeros(bh - ev_emb.shape[0], ev_emb.shape[1],
                                                         device=ev_emb.device, dtype=ev_emb.dtype)])
            else: ev_emb = ev_emb[:bh]
        if rel.shape[0] != bh:
            dr = self.cfg.get("rsf", {}).get("default_reliability", 0.5)
            if rel.shape[0] < bh:
                rel = torch.cat([rel, torch.full((bh - rel.shape[0],), dr, device=rel.device)])
            else: rel = rel[:bh]

        H_fused, risk_scores, r_raw, delta = self.rsf(H_original, ev_emb, rel)

        # --- Pass 2: 用 H_fused 替换 connector 输出, 再 forward ---
        self.hook.clear()
        self.hook.set_replacement(H_fused)
        out = self.model(**model_kwargs)
        self.hook.clear_replacement()

        return {"logits": out.logits, "H_original": H_original, "H_fused": H_fused,
                "risk_scores": risk_scores, "r_raw": r_raw}

    # ------------------------------------------------------------------
    # 普通 forward (不经过 RSF, 用于 baseline / ref)
    # ------------------------------------------------------------------
    def forward_current(self, **kw):
        """不经过 RSF 的普通 forward (只读 hook)"""
        self.hook.clear()
        self.hook.clear_replacement()
        out = self.model(**kw)
        return {"logits": out.logits, "connector_activation": self.hook.get()}

    def forward_reference(self, **kw):
        self.ref_hook.clear()
        rd, td = self._dev(self.ref_model), self._dev(self.model)
        rkw = {k: self._to_dev(v, rd) for k, v in kw.items()}
        with torch.no_grad(): out = self.ref_model(**rkw)
        rH = self.ref_hook.get()
        logits = out.logits if out.logits.device == td else out.logits.to(td)
        if rH is not None and rH.device != td: rH = rH.to(td)
        return {"logits": logits, "connector_activation": rH}

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    def encode_evidence(self, ev_str, dev):
        return self.evidence_encoder.encode(ev_str, self.embed_layer, dev)

    def compute_risk_scores(self, H, ev_str, rel):
        """只算风险分数, 不替换 connector (向后兼容)"""
        ev = self.encode_evidence(ev_str, H.device)
        bh = H.shape[0]
        if ev.shape[0] != bh:
            if ev.shape[0] < bh: ev = torch.cat([ev, torch.zeros(bh-ev.shape[0], ev.shape[1], device=ev.device, dtype=ev.dtype)])
            else: ev = ev[:bh]
        if rel.shape[0] != bh:
            dr = self.cfg.get("rsf",{}).get("default_reliability",0.5)
            if rel.shape[0] < bh: rel = torch.cat([rel, torch.full((bh-rel.shape[0],), dr, device=rel.device)])
            else: rel = rel[:bh]
        return self.rsf(H, ev, rel)

    def pool_connector(self, H):
        return H.mean(dim=1)

    def get_trainable_params(self):
        return [p for p in self.model.parameters() if p.requires_grad] + \
               [p for p in self.rsf.parameters() if p.requires_grad]

    def save_rsf(self, path): torch.save(self.rsf.state_dict(), path)
    def load_rsf(self, path): self.rsf.load_state_dict(torch.load(path, map_location="cpu"))
