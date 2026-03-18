"""
EviGuard v4 — RSF (Risk-Structured Fusion) 模块

★ 核心修复 (Problem 1): RSF 不再只做风险打分。
  ConnectorInterventionHook 会在 forward 时 **替换** connector 输出为 H_fused,
  使得 evidence-aware 表示真正流入 LLaVA 的 language_model。

创新点1: 显/隐特征可信融合
创新点2: 方向性风险分解
"""
import logging
from typing import Optional, Tuple
import torch, torch.nn as nn, torch.nn.functional as F

logger = logging.getLogger("eviguard.rsf")


# ============================================================
# 1. Bayesian 置信门控
# ============================================================
class CredibleFusionGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_mlp = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.gate_mlp[2].weight)
        nn.init.zeros_(self.gate_mlp[2].bias)

    def forward(self, c_explicit, c_implicit):
        c_exp = c_explicit.float().clamp(0, 1)
        c_imp = c_implicit.float().clamp(0, 1)
        feat = torch.stack([c_exp, c_imp, (c_exp - c_imp).abs()], dim=-1)
        return torch.sigmoid(self.gate_mlp(feat)).squeeze(-1)


# ============================================================
# 2. RSF 主模块
# ============================================================
class RSFModule(nn.Module):
    def __init__(self, embed_dim=4096, bottleneck_dim=512, dropout=0.1):
        super().__init__()
        self.embed_dim, self.bottleneck_dim = embed_dim, bottleneck_dim
        self.W_exp = nn.Linear(embed_dim, bottleneck_dim)
        self.W_imp = nn.Linear(embed_dim, bottleneck_dim)
        self.cred_gate = CredibleFusionGate()
        self.z_dropout = nn.Dropout(dropout)
        self.w_r = nn.Linear(bottleneck_dim, 1)
        self.W_delta = nn.Linear(bottleneck_dim, embed_dim)
        self.risk_temperature = nn.Parameter(torch.tensor(1.0))
        for m in (self.W_exp, self.W_imp):
            nn.init.xavier_uniform_(m.weight, gain=0.1); nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.w_r.weight, gain=0.1)
        nn.init.constant_(self.w_r.bias, -0.5)
        nn.init.xavier_uniform_(self.W_delta.weight, gain=0.01)
        nn.init.zeros_(self.W_delta.bias)
        logger.info("RSF v4: embed=%d bottle=%d params=%s",
                     embed_dim, bottleneck_dim,
                     f"{sum(p.numel() for p in self.parameters()):,}")

    def forward(self, H, evidence_embedding, reliability):
        """Returns H_fused [B,T_v,d], risk_scores [B], r_raw [B], delta [B,d]"""
        B, T_v, d = H.shape
        in_dtype = self.W_imp.weight.dtype
        out_dtype = H.dtype

        H_in = H.to(dtype=in_dtype)
        ev_in = evidence_embedding.to(dtype=in_dtype)
        rel_in = reliability.to(dtype=in_dtype)

        z_exp = F.gelu(self.W_exp(ev_in))
        h_pool = H_in.mean(dim=1)
        z_imp = F.gelu(self.W_imp(h_pool))
        z_imp_norm = z_imp.norm(dim=-1)
        c_imp = torch.sigmoid(z_imp_norm - z_imp_norm.mean())
        alpha = self.cred_gate(rel_in, c_imp).unsqueeze(-1)
        z = alpha * z_exp + (1.0 - alpha) * z_imp
        z = self.z_dropout(z)
        temp = self.risk_temperature.clamp(0.1, 5.0)
        r_raw = torch.sigmoid(self.w_r(z) / temp).squeeze(-1)
        risk_scores = (rel_in * r_raw).clamp(0.0, 1.0)
        delta = self.W_delta(z)
        delta_bc = delta.unsqueeze(1).expand_as(H_in)
        r_bc = r_raw.view(B, 1, 1).expand(B, T_v, 1)
        H_fused = H_in + r_bc * delta_bc
        H_fused = H_fused.to(dtype=out_dtype)
        return H_fused, risk_scores, r_raw, delta


# ============================================================
# 3. 方向性投影工具
# ============================================================
def project_to_subspace(H, basis):
    if basis is None:
        return torch.zeros_like(H)
    B_mat = basis.to(H.device, dtype=torch.float32)
    return (H.float() @ B_mat @ B_mat.T).to(H.dtype)

def directional_erase(H, basis, strength=1.0):
    return H - strength * project_to_subspace(H, basis)

def compute_risk_energy(H, basis):
    proj = project_to_subspace(H, basis).float()
    h32 = H.float()
    return (proj ** 2).sum(-1) / (h32 ** 2).sum(-1).clamp(min=1e-8)


# ============================================================
# 4. 证据编码器
# ============================================================
class EvidenceEncoder:
    def __init__(self, tokenizer, max_tokens=64):
        self.tokenizer, self.max_tokens = tokenizer, max_tokens

    def encode(self, evidence_strings, embedding_layer, device):
        enc = self.tokenizer(evidence_strings, max_length=self.max_tokens,
                             padding="max_length", truncation=True,
                             return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            emb = embedding_layer(ids)
        m = mask.unsqueeze(-1).float()
        return (emb * m).sum(1) / m.sum(1).clamp(min=1)


# ============================================================
# 5. Hook: 只读捕获 (用于 ref model 和收集激活)
# ============================================================
class ConnectorHookWithGrad:
    def __init__(self):
        self._activation = None; self._handle = None
    def _hook_fn(self, module, inp, out):
        self._activation = out
    def register(self, module):
        self._handle = module.register_forward_hook(self._hook_fn)
    def get(self):  return self._activation
    def clear(self): self._activation = None
    def remove(self):
        if self._handle: self._handle.remove()


# ============================================================
# 6. ★ Intervention Hook: 替换 connector 输出为 H_fused
#    这是 Problem 1 的核心修复
# ============================================================
class ConnectorInterventionHook:
    """注册在 connector 上的 forward hook。
    当 self._replacement 不为 None 时, 用它 **替换** connector 输出,
    从而让 RSF 融合后的表示真正流入 LLaVA 的 language_model。
    当 self._replacement 为 None 时, 只读不改 (等效于 ConnectorHookWithGrad)。
    """
    def __init__(self):
        self._activation = None
        self._replacement = None
        self._handle = None

    def _hook_fn(self, module, inp, out):
        self._activation = out
        if self._replacement is not None:
            # ★ 核心: 替换 connector 输出
            return self._replacement

    def register(self, module):
        self._handle = module.register_forward_hook(self._hook_fn)

    def set_replacement(self, tensor):
        """设置要注入的 H_fused; 下次 forward 会自动替换"""
        self._replacement = tensor

    def clear_replacement(self):
        """清除替换, 恢复为只读模式"""
        self._replacement = None

    def get(self): return self._activation
    def clear(self): self._activation = None; self._replacement = None
    def remove(self):
        if self._handle: self._handle.remove()
