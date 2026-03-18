"""
EviGuard v9 — CLSU: 风险子空间 + 损失体系

★ 核心改动: PO+PD 作为训练骨架, RSF+CLSU 作为核心创新模块

训练骨架 (对齐 SafeEraser idkpd):
  1. PO loss: forget(idk) + retain concat → 单次 CE (SafeEraser "idk" 方式)
  2. PD loss: pd 样本的 CE (SafeEraser PD 方式)

创新模块:
  3. Risk-weighted PO: RSF risk_scores 加权 forget 样本的 CE 损失
  4. Dir suppress: 风险子空间投影抑制
  5. Orth preserve: 正交子空间保护
  6. CM consistency: retain projector cosine
  7. Conf regulariser: RSF 门控校准

完整损失:
  L = L_po^risk + lambda_pd * L_pd + lambda_s * L_sup + lambda_orth * L_orth
    + lambda_cm * L_cm + lambda_conf * L_conf
"""
import logging, random
from typing import Dict, Optional
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from src.modules.rsf import project_to_subspace, compute_risk_energy

logger = logging.getLogger("eviguard.clsu")


# ============================================================
# 风险子空间估计
# ============================================================
class RiskSubspace:
    def __init__(self, rank_k=48, device="cpu"):
        self.rank_k = rank_k
        self.device = device
        self.basis = self.centroid = self.eigenvalues = self.explained_var = None
        self.is_fitted = False

    def fit(self, activations, risk_weights, min_samples=50):
        N, d = activations.shape
        if N < min_samples:
            logger.warning("样本不足 (%d<%d), fallback", N, min_samples)
            self.basis = torch.eye(d, self.rank_k, device=self.device)
            self.centroid = torch.zeros(d, device=self.device)
            self.is_fitted = True
            return {"status": "fallback", "n_samples": N}
        w = risk_weights.float().to(self.device)
        w = w / (w.sum() + 1e-8)
        acts = activations.float().to(self.device)
        self.centroid = (w.unsqueeze(1) * acts).sum(0)
        h_bar = acts - self.centroid.unsqueeze(0)
        weighted = torch.sqrt(w).unsqueeze(1) * h_bar
        try:
            U, S, Vt = torch.linalg.svd(weighted, full_matrices=False)
        except RuntimeError:
            U, S, Vt = torch.linalg.svd(weighted.cpu(), full_matrices=False)
            S, Vt = S.to(self.device), Vt.to(self.device)
        k = min(self.rank_k, S.shape[0], d)
        self.basis = Vt[:k].T.contiguous()
        self.eigenvalues = (S[:k] ** 2).cpu().numpy()
        total = (S ** 2).sum().item()
        self.explained_var = (np.cumsum(self.eigenvalues) / (total + 1e-8)).tolist()
        self.is_fitted = True
        ev = float(self.explained_var[-1]) if self.explained_var else 0
        logger.info("风险子空间: k=%d, explained_var=%.3f, N=%d", k, ev, N)
        return {"status": "fitted", "n_samples": N, "rank_k": k, "explained_var_topk": ev}

    def project_risk(self, h): return project_to_subspace(h, self.basis)
    def project_ortho(self, h): return h.float() - self.project_risk(h)
    def risk_energy(self, h): return compute_risk_energy(h, self.basis)

    def save(self, path):
        torch.save({
            "basis": self.basis.cpu() if self.basis is not None else None,
            "centroid": self.centroid.cpu() if self.centroid is not None else None,
            "eigenvalues": self.eigenvalues, "explained_var": self.explained_var,
            "rank_k": self.rank_k,
        }, path)

    def load(self, path):
        s = torch.load(path, map_location="cpu")
        self.basis, self.centroid = s["basis"], s["centroid"]
        self.eigenvalues, self.explained_var, self.rank_k = s["eigenvalues"], s["explained_var"], s["rank_k"]
        self.is_fitted = True


# ============================================================
# CLSULoss — v9 (PO+PD 骨架 + RSF/CLSU 创新)
# ============================================================
class CLSULoss(nn.Module):
    def __init__(self, lambda_pd=1.0, lambda_s=0.3, lambda_orth=0.3,
                 lambda_cm=0.2, lambda_conf=0.05, gamma=1.0, epsilon=0.05,
                 risk_amplify=1.5):
        super().__init__()
        self.lambda_pd = lambda_pd
        self.lambda_s = lambda_s
        self.lambda_orth = lambda_orth
        self.lambda_cm = lambda_cm
        self.lambda_conf = lambda_conf
        self.gamma = gamma
        self.epsilon = epsilon
        self.risk_amplify = risk_amplify

    def risk_weight(self, rs):
        rs = torch.nan_to_num(rs.float(), nan=self.epsilon).clamp(self.epsilon, 1.0)
        w = rs.pow(self.gamma)
        return w / (w.mean() + 1e-8)

    def _dev(self, *ts):
        for t in ts:
            if isinstance(t, torch.Tensor): return t.device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _safe(self, x, name, info):
        if not isinstance(x, torch.Tensor): x = torch.tensor(float(x))
        if x.numel() != 1: x = x.mean()
        if not torch.isfinite(x):
            info[f"{name}_nf"] = 1
            return torch.zeros((), device=x.device, dtype=x.dtype)
        info[f"{name}_nf"] = 0
        return x

    def _san(self, logits):
        return torch.nan_to_num(logits.float(), nan=0, posinf=50, neginf=-50).clamp(-50, 50)

    def _per_sample_ce(self, logits, labels, mask):
        logits = self._san(logits)
        B, T, V = logits.shape
        sl = logits[:, :-1].contiguous()
        slb = labels.long()[:, 1:].contiguous()
        sm = (mask[:, 1:].float() > 0).float()
        tl = nn.CrossEntropyLoss(reduction="none", ignore_index=-100)(
            sl.view(-1, V), slb.view(-1)).view(B, T - 1)
        tl = torch.nan_to_num(tl, nan=0, posinf=0, neginf=0)
        v = sm * (slb != -100).float()
        return (tl * v).sum(1) / v.sum(1).clamp(1)

    # 1. Risk-weighted PO loss
    def po_risk_loss(self, logits, labels, mask, risk_scores, forget_mask, retain_mask):
        ce = self._per_sample_ce(logits, labels, mask)
        w = torch.ones_like(ce)
        if risk_scores is not None and forget_mask.any():
            rw = self.risk_weight(risk_scores)
            w = torch.where(forget_mask, rw * self.risk_amplify, w)
        loss = (w * ce).mean()
        info = {
            "po_loss": loss.detach().item(),
            "forget_ce": ce[forget_mask].mean().item() if forget_mask.any() else 0,
            "retain_ce": ce[retain_mask].mean().item() if retain_mask.any() else 0,
        }
        if risk_scores is not None and forget_mask.any():
            info["mean_risk_w"] = rw[forget_mask].mean().item()
        return loss, info

    # 2. PD loss
    def pd_loss(self, logits, labels, mask):
        l = self._per_sample_ce(logits, labels, mask).mean()
        return l, {"pd_loss": l.detach().item()}

    # 3. Directional suppress
    def directional_suppress_loss(self, H_forget, subspace):
        proj = subspace.project_risk(H_forget)
        proj = torch.nan_to_num(proj.float(), nan=0, posinf=0, neginf=0)
        l = (proj ** 2).mean()
        return l, {"dir_suppress": l.detach().item()}

    # 4. Orthogonal preserve
    def orthogonal_preserve_loss(self, H_cur, H_ref, subspace):
        diff = H_cur.float() - H_ref.float().detach()
        ortho = diff - subspace.project_risk(diff)
        ortho = torch.nan_to_num(ortho, nan=0, posinf=0, neginf=0)
        l = (ortho ** 2).mean()
        return l, {"orth_preserve": l.detach().item()}

    # 5. CM loss
    def cm_loss(self, hc, hr):
        hc = torch.nan_to_num(hc.float())
        hr = torch.nan_to_num(hr.float().detach())
        cos = F.cosine_similarity(hc, hr, dim=-1, eps=1e-8)
        l = (1 - torch.nan_to_num(cos)).mean()
        return l, {"cm_loss": l.detach().item(), "mean_cos": cos.mean().item()}

    # 6. Confidence regulariser
    def confidence_reg_loss(self, risk_scores, forget_mask, retain_mask):
        parts = []
        if forget_mask.any(): parts.append((1.0 - risk_scores[forget_mask]).mean())
        if retain_mask.any(): parts.append(risk_scores[retain_mask].mean())
        if not parts: return torch.tensor(0.), {"conf_reg": 0.}
        l = sum(parts) / len(parts)
        return l, {"conf_reg": l.detach().item()}

    # Forward
    def forward(self,
                po_logits=None, po_labels=None, po_mask=None,
                po_risk_scores=None, po_forget_mask=None, po_retain_mask=None,
                pd_logits=None, pd_labels=None, pd_mask=None,
                forget_H=None, forget_H_ref=None,
                retain_H=None, retain_H_ref=None,
                risk_subspace=None,
                full_risk_scores=None, full_forget_mask=None, full_retain_mask=None):

        dev = self._dev(po_logits, pd_logits, forget_H, retain_H)
        total = torch.zeros((), device=dev, dtype=torch.float32)
        info = {}

        # 1. Risk-weighted PO (backbone)
        if po_logits is not None and po_labels is not None:
            l, d = self.po_risk_loss(po_logits, po_labels, po_mask,
                                     po_risk_scores, po_forget_mask, po_retain_mask)
            total = total + self._safe(l, "po", info); info.update(d)

        # 2. PD (backbone)
        if pd_logits is not None and pd_labels is not None:
            l, d = self.pd_loss(pd_logits, pd_labels, pd_mask)
            total = total + self.lambda_pd * self._safe(l, "pd", info); info.update(d)

        # 3. Dir suppress (CLSU)
        ss = risk_subspace
        if forget_H is not None and ss is not None and ss.is_fitted:
            l, d = self.directional_suppress_loss(forget_H, ss)
            total = total + self.lambda_s * self._safe(l, "dir_sup", info); info.update(d)

        # 4. Orth preserve (CLSU)
        if retain_H is not None and retain_H_ref is not None and ss is not None and ss.is_fitted:
            l, d = self.orthogonal_preserve_loss(retain_H, retain_H_ref, ss)
            total = total + self.lambda_orth * self._safe(l, "orth", info); info.update(d)

        # 5. CM (CLSU)
        if retain_H is not None and retain_H_ref is not None:
            hc = retain_H.mean(1) if retain_H.dim() == 3 else retain_H
            hr = retain_H_ref.mean(1) if retain_H_ref.dim() == 3 else retain_H_ref
            l, d = self.cm_loss(hc, hr)
            total = total + self.lambda_cm * self._safe(l, "cm", info); info.update(d)

        # 6. Conf reg
        if full_risk_scores is not None and full_forget_mask is not None:
            l, d = self.confidence_reg_loss(full_risk_scores, full_forget_mask, full_retain_mask)
            total = total + self.lambda_conf * self._safe(l, "conf", info); info.update(d)

        total = self._safe(total, "total", info)
        info["total_loss"] = total.detach().item()
        return total, info
