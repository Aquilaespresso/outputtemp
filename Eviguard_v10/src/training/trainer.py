"""
EviGuard v9 — 训练器

★ 核心架构: PO+PD 作为训练骨架, RSF+CLSU+Feedback 作为核心创新模块

对齐 SafeEraser "idkpd" 的训练方式:
  - forget 样本在数据层面已替换为 idk refusal answer
  - forget + retain concat → 单次 forward → CE loss (PO backbone)
  - pd 样本 → 单独 forward → CE loss (PD branch)
  - 两个 loss 相加: loss = po_loss + pd_loss (与 SafeEraser 完全一致)

创新模块叠加:
  - RSF risk_scores 加权 forget 样本的 CE 损失 (risk-weighted PO)
  - CLSU: directional suppress + orthogonal preserve + CM consistency
  - Feedback correction: 迭代挖掘 residual hard samples, 重估风险子空间

训练流程:
  Stage 1: RSF 训练 + 风险校准 + 子空间估计
    - 用 PO+PD backbone 训练, 同时训练 RSF
  Stage 2: 联合训练 (PO+PD + RSF risk weighting + CLSU)
    - 多轮 feedback iteration
"""
import time, logging, random
from pathlib import Path
import torch, torch.nn as nn
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
from transformers import get_linear_schedule_with_warmup
from src.modules.clsu import RiskSubspace, CLSULoss
from src.modules.rsf import compute_risk_energy
from src.utils.helpers import MetricTracker, StateSaver, save_checkpoint, find_latest_checkpoint

logger = logging.getLogger("eviguard.trainer")


class EviGuardTrainer:
    def __init__(self, eviguard_model, train_loader, val_loader=None, cfg=None):
        self.model = eviguard_model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.tcfg = cfg["training"]
        self.lcfg = cfg["loss"]
        self.scfg = cfg["subspace"]
        self.device = next(eviguard_model.model.parameters()).device

        # ★ 简化损失配置: 对齐 SafeEraser 的简单 loss 结构
        self.criterion = CLSULoss(
            lambda_pd=self.lcfg.get("lambda_pd", 1.0),
            lambda_s=self.lcfg.get("lambda_s", 0.3),
            lambda_orth=self.lcfg.get("lambda_orth", 0.3),
            lambda_cm=self.lcfg.get("lambda_cm", 0.2),
            lambda_conf=self.lcfg.get("lambda_conf", 0.05),
            gamma=self.lcfg.get("gamma", 1.0),
            epsilon=self.lcfg.get("epsilon", 0.05),
            risk_amplify=self.lcfg.get("risk_amplify", 1.5),
        )
        self.risk_subspace = RiskSubspace(
            rank_k=self.scfg["rank_k"], device=str(self.device))

        self.optimizer = AdamW(
            self.model.get_trainable_params(),
            lr=self.tcfg["learning_rate"],
            weight_decay=0.01)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            self.tcfg["warmup_steps"],
            self.tcfg["total_steps"])
        self.use_amp = self.tcfg.get("mixed_precision", "fp16") != "no"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        self.metrics = MetricTracker(cfg["paths"]["log_dir"])
        self.state_saver = StateSaver(str(Path(cfg["paths"]["output_dir"]) / "intermediates"))
        self.grad_accum = self.tcfg.get("gradient_accumulation_steps", 4)
        self.optimizer.zero_grad(set_to_none=True)
        self.checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"])
        self.resume_state = None
        self.state_json_path = Path(cfg["paths"]["output_dir"]) / "intermediates" / "training_state.json"

    def _risk_state_dict(self):
        return {
            "basis": self.risk_subspace.basis.detach().cpu() if self.risk_subspace.basis is not None else None,
            "centroid": self.risk_subspace.centroid.detach().cpu() if self.risk_subspace.centroid is not None else None,
            "eigenvalues": self.risk_subspace.eigenvalues,
            "explained_var": self.risk_subspace.explained_var,
            "rank_k": self.risk_subspace.rank_k,
            "is_fitted": self.risk_subspace.is_fitted,
        }
    
    def _load_risk_state_dict(self, state):
        if not state:
            return
        self.risk_subspace.basis = state.get("basis")
        self.risk_subspace.centroid = state.get("centroid")
        self.risk_subspace.eigenvalues = state.get("eigenvalues")
        self.risk_subspace.explained_var = state.get("explained_var")
        self.risk_subspace.rank_k = state.get("rank_k", self.risk_subspace.rank_k)
        self.risk_subspace.is_fitted = bool(state.get("is_fitted", state.get("basis") is not None))
    
    def _save_training_state_json(self, payload):
        self.state_saver.save_json("training_state_latest", payload, step=payload.get("global_step", 0))
        self.state_json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_json_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            import json as _json
            _json.dump(payload, f, indent=2, default=str, ensure_ascii=False)
        tmp.replace(self.state_json_path)
    
    def _save_resume_checkpoint(self, step, info, stage, iteration=0, stage1_step=0):
        payload = {
            "stage": stage,
            "global_step": step,
            "stage1_step": stage1_step,
            "feedback_iteration": iteration,
            "rsf_state_dict": {k: v.detach().cpu() for k, v in self.model.rsf.state_dict().items()},
            "risk_subspace_state": self._risk_state_dict(),
            "metrics_history": list(self.metrics.history),
            "scaler_state_dict": self.scaler.state_dict() if self.use_amp else None,
        }
        ckpt_path = self.checkpoint_dir / f"ckpt_{step}.pt"
        save_checkpoint(self.model.model, self.optimizer, self.scheduler, step, info, str(ckpt_path), extra=payload)
        self._save_training_state_json({
            "latest_checkpoint": str(ckpt_path),
            "stage": stage,
            "global_step": step,
            "stage1_step": stage1_step,
            "feedback_iteration": iteration,
            "updated_at": time.time(),
        })
        return ckpt_path
    
    def load_resume_checkpoint(self, checkpoint_path=None):
        checkpoint_path = checkpoint_path or find_latest_checkpoint(self.checkpoint_dir)
        if not checkpoint_path or not Path(checkpoint_path).exists():
            logger.info("No checkpoint found for resume.")
            return None
        logger.info("Resuming from checkpoint: %s", checkpoint_path)
        state = torch.load(checkpoint_path, map_location="cpu")
        trainable_state = state.get("trainable_state_dict")
        if trainable_state:
            missing, unexpected = self.model.model.load_state_dict(trainable_state, strict=False)
            logger.info("Loaded trainable model state (missing=%d, unexpected=%d)", len(missing), len(unexpected))
        elif state.get("model_state_dict"):
            self.model.model.load_state_dict(state["model_state_dict"], strict=False)
        if state.get("optimizer_state_dict"):
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if state.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        if state.get("rsf_state_dict"):
            self.model.rsf.load_state_dict(state["rsf_state_dict"], strict=False)
        if state.get("risk_subspace_state"):
            self._load_risk_state_dict(state["risk_subspace_state"])
        if self.use_amp and state.get("scaler_state_dict"):
            try:
                self.scaler.load_state_dict(state["scaler_state_dict"])
            except Exception as e:
                logger.warning("Failed to load AMP scaler state: %s", e)
        if state.get("metrics_history"):
            self.metrics.history = list(state.get("metrics_history") or [])
        self.resume_state = {
            "checkpoint_path": checkpoint_path,
            "stage": state.get("stage", "s1"),
            "global_step": int(state.get("global_step", state.get("step", 0)) or 0),
            "stage1_step": int(state.get("stage1_step", 0) or 0),
            "feedback_iteration": int(state.get("feedback_iteration", 0) or 0),
        }
        return self.resume_state

    def _has_any_grad(self):
        return any(p.grad is not None for p in self.model.get_trainable_params())

    # ================================================================
    # Stage 1: RSF 训练 + PO+PD backbone + 子空间估计
    # ================================================================

    def stage1_risk_calibration(self):
        logger.info("=" * 60)
        logger.info("Stage 1: RSF training + PO+PD backbone + subspace estimation")
        logger.info("=" * 60)
        self.model.model.train()
        self.model.rsf.train()
        start_step = int((self.resume_state or {}).get("stage1_step", 0)) if (self.resume_state or {}).get("stage") == "s1" else 0
        if start_step:
            logger.info("Stage 1 resume from step %d/%d", start_step, self.tcfg["stage1_steps"])
        di = iter(self.train_loader)
        for step in range(start_step + 1, self.tcfg["stage1_steps"] + 1):
            try:
                batch = next(di)
            except StopIteration:
                di = iter(self.train_loader)
                batch = next(di)
            loss, info = self._step_s1(batch, step)
            if step % self.tcfg.get("log_every_steps", 10) == 0:
                logger.info("[S1] %d/%d loss=%.4f risk=%.3f",
                            step, self.tcfg["stage1_steps"],
                            info.get("total_loss", 0), info.get("mean_risk", 0))
                self.metrics.update(step=step, stage="s1", **info)
                self._save_training_state_json({"stage": "s1", "global_step": step, "stage1_step": step, "updated_at": time.time()})
            if step % 100 == 1:
                ev_strs = batch.get("evidence_strings", [])
                cats = batch.get("categories", [])
                for ei in range(min(2, len(ev_strs))):
                    logger.info("[S1-evidence] sample %d cat=%s evidence='%s'",
                                ei, cats[ei] if ei < len(cats) else "?",
                                ev_strs[ei][:200] if ev_strs[ei] else "(empty)")
            if step % self.tcfg.get("save_every_steps", 400) == 0 or step == self.tcfg["stage1_steps"]:
                self._save_resume_checkpoint(step, info, stage="s1", iteration=0, stage1_step=step)
    
        logger.info("Collecting calibrated activations for subspace ...")
        acts, risks, rels = self._collect_activations()
        weights = risks * rels
        self.state_saver.save_tensor("s1_acts", acts, self.tcfg["stage1_steps"])
        diag = self.risk_subspace.fit(acts, weights)
        self.state_saver.save_json("subspace_diag", diag, self.tcfg["stage1_steps"])
        ck = Path(self.cfg["paths"]["checkpoint_dir"])
        self.risk_subspace.save(str(ck / "risk_subspace_init.pt"))
        self._save_resume_checkpoint(self.tcfg["stage1_steps"], {"stage1_diag": diag}, stage="s1_complete", iteration=0, stage1_step=self.tcfg["stage1_steps"])
        return diag

    def _step_s1(self, batch, step):
        """
        ★ Stage 1: PO+PD backbone + RSF training

        对齐 SafeEraser idkpd:
          1. concat forget(idk) + retain → forward → CE loss (PO)
          2. pd → forward → CE loss (PD)
          3. loss = po_loss + pd_loss
          4. ★ 创新: forget 的 CE 用 RSF risk_scores 加权
        """
        from src.data.datasets import prepare_model_inputs
        inp = prepare_model_inputs(batch, self.model.processor, self.model.tokenizer,
                                   self.tcfg["max_seq_length"], self.device)

        fm = inp["forget_mask"]
        rm = inp["retain_mask"]
        pm = inp["pd_mask"]

        with autocast(device_type="cuda", enabled=self.use_amp):
            # ★ SafeEraser 方式: concat forget + retain → 单次 forward
            po_mask = fm | rm  # forget 和 retain 都参与 PO
            if po_mask.any():
                po_kw = dict(
                    input_ids=inp["input_ids"][po_mask],
                    attention_mask=inp["attention_mask"][po_mask],
                    pixel_values=self._filter_pixels(inp, po_mask),
                )
                # ★ 用 RSF forward (训练 RSF + 获取 risk scores)
                po_ev = [inp["evidence_strings"][i] for i in range(len(po_mask)) if po_mask[i]]
                po_rel = inp["reliabilities"][po_mask]
                rsf_out = self.model.forward_with_rsf(
                    evidence_strings=po_ev,
                    reliabilities=po_rel,
                    **po_kw)
                po_logits = rsf_out["logits"]
                po_labels = inp["labels"][po_mask]
                po_attn = inp["attention_mask"][po_mask]
                risk_scores = rsf_out["risk_scores"]

                # 构建 po batch 内的 forget/retain mask
                po_fm = fm[po_mask]
                po_rm = rm[po_mask]

                # PO CE loss (risk-weighted)
                po_ce = self.criterion._per_sample_ce(po_logits, po_labels, po_attn)
                w = torch.ones_like(po_ce)
                if risk_scores is not None and po_fm.any():
                    rw = self.criterion.risk_weight(risk_scores)
                    amp = self.lcfg.get("risk_amplify", 1.5)
                    w = torch.where(po_fm, rw * amp, w)
                po_loss = (w * po_ce).mean()
            else:
                po_loss = torch.tensor(0., device=self.device)
                risk_scores = None

            # PD CE loss
            if pm.any():
                pd_kw = dict(
                    input_ids=inp["input_ids"][pm],
                    attention_mask=inp["attention_mask"][pm],
                    pixel_values=self._filter_pixels(inp, pm),
                )
                pd_out = self.model.forward_with_rsf(
                    evidence_strings=[inp["evidence_strings"][i] for i in range(len(pm)) if pm[i]],
                    reliabilities=inp["reliabilities"][pm],
                    **pd_kw)
                pd_logits = pd_out["logits"]
                pd_labels = inp["labels"][pm]
                pd_attn = inp["attention_mask"][pm]
                pd_loss = self.criterion._per_sample_ce(pd_logits, pd_labels, pd_attn).mean()
            else:
                pd_loss = torch.tensor(0., device=self.device)

            # ★ 对齐 SafeEraser: loss = po_loss + pd_loss
            loss = po_loss + self.lcfg.get("lambda_pd", 1.0) * pd_loss

            if not loss.requires_grad:
                loss = po_logits.sum() * 0.0 if po_mask.any() else torch.tensor(0., device=self.device, requires_grad=True)

        did_backward = False
        if loss.requires_grad:
            self.scaler.scale(loss / self.grad_accum).backward()
            did_backward = True
        if step % self.grad_accum == 0 and (did_backward or self._has_any_grad()):
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.get_trainable_params(),
                                     self.tcfg.get("max_grad_norm", 1.0))
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()

        info = {"total_loss": loss.item(), "po_loss": po_loss.item(), "pd_loss": pd_loss.item()}
        if risk_scores is not None:
            info["mean_risk"] = risk_scores.mean().item()
        return loss, info

    # ================================================================
    # Stage 2: PO+PD backbone + RSF risk weighting + CLSU
    # ================================================================

    def stage2_selective_unlearning(self):
        logger.info("=" * 60)
        logger.info("Stage 2: CLSU — PO+PD backbone + risk weighting + directional unlearning")
        logger.info("=" * 60)
        n_iter = self.tcfg.get("num_feedback_iterations", 3)
        spi = self.tcfg["stage2_steps"] // n_iter
        gs = self.tcfg["stage1_steps"]
        resume_stage = (self.resume_state or {}).get("stage")
        resume_global = int((self.resume_state or {}).get("global_step", gs) or gs)
        resume_iter = int((self.resume_state or {}).get("feedback_iteration", 0) or 0)
        if resume_stage and resume_stage.startswith("s2"):
            gs = max(gs, resume_global)
            logger.info("Stage 2 resume from global step %d (iteration hint=%d)", gs, resume_iter)
    
        for it in range(1, n_iter + 1):
            iter_start = self.tcfg["stage1_steps"] + (it - 1) * spi + 1
            iter_end = self.tcfg["stage1_steps"] + it * spi
            if resume_stage and resume_stage.startswith("s2") and gs >= iter_end:
                logger.info("--- feedback iteration %d/%d already completed, skip ---", it, n_iter)
                continue
            logger.info("--- feedback iteration %d/%d ---", it, n_iter)
            self.model.model.train()
            self.model.rsf.train()
            di = iter(self.train_loader)
            start_local = 0
            if resume_stage and resume_stage.startswith("s2") and iter_start <= gs < iter_end:
                start_local = gs - iter_start + 1
                logger.info("Resume iteration %d from local step %d/%d", it, start_local, spi)
            for _ in range(start_local + 1, spi + 1):
                gs += 1
                try:
                    batch = next(di)
                except StopIteration:
                    di = iter(self.train_loader)
                    batch = next(di)
                loss, info = self._step_s2(batch, gs)
                if gs % self.tcfg.get("log_every_steps", 10) == 0:
                    logger.info(
                        "[S2-%d] %d total=%.4f po=%.4f pd=%.4f dsup=%.4f orth=%.4f cm=%.4f",
                        it, gs,
                        info.get("total_loss", 0),
                        info.get("po_loss", 0),
                        info.get("pd_loss", 0),
                        info.get("dir_suppress", 0),
                        info.get("orth_preserve", 0),
                        info.get("cm_loss", 0))
                    self.metrics.update(step=gs, stage="s2", iteration=it, **info)
                    self._save_training_state_json({"stage": "s2", "global_step": gs, "stage1_step": self.tcfg["stage1_steps"], "feedback_iteration": it, "updated_at": time.time()})
                if gs % self.tcfg.get("save_every_steps", 400) == 0:
                    ck = Path(self.cfg["paths"]["checkpoint_dir"])
                    self._save_resume_checkpoint(gs, info, stage="s2", iteration=it, stage1_step=self.tcfg["stage1_steps"])
                    self.model.save_rsf(str(ck / f"rsf_{gs}.pt"))
    
            if it < n_iter:
                logger.info("Feedback: collecting hard samples ...")
                ha, hr, hc = self._collect_hard_samples()
                if ha.shape[0] > 10:
                    self.risk_subspace.fit(ha, hr * hc)
                    ck = Path(self.cfg["paths"]["checkpoint_dir"])
                    self.risk_subspace.save(str(ck / f"risk_subspace_iter{it}.pt"))
                    logger.info("Re-estimated subspace from %d hard samples", ha.shape[0])
                    self._save_resume_checkpoint(gs, {"hard_samples": int(ha.shape[0])}, stage="s2", iteration=it, stage1_step=self.tcfg["stage1_steps"])
    
        self.metrics.save("training_metrics.json")
        self.state_saver.save_manifest()

    def _step_s2(self, batch, step):
        """
        ★ Stage 2: PO+PD backbone + CLSU

        与 Stage 1 的区别:
          - 增加 CLSU 损失项 (directional suppress, orthogonal preserve, CM)
          - 使用 reference model 获取原始 connector 表示
        """
        from src.data.datasets import prepare_model_inputs
        inp = prepare_model_inputs(batch, self.model.processor, self.model.tokenizer,
                                   self.tcfg["max_seq_length"], self.device)

        fm = inp["forget_mask"]
        rm = inp["retain_mask"]
        pm = inp["pd_mask"]

        with autocast(device_type="cuda", enabled=self.use_amp):
            # ---- PO branch: concat forget(idk) + retain ----
            po_mask = fm | rm
            po_logits = po_labels = po_attn = risk_scores = None
            po_fm = po_rm = None
            Hc_forget = Hc_retain = Hr_forget = Hr_retain = None
            full_rs = torch.zeros(len(fm), device=self.device)

            if po_mask.any():
                po_kw = dict(
                    input_ids=inp["input_ids"][po_mask],
                    attention_mask=inp["attention_mask"][po_mask],
                    pixel_values=self._filter_pixels(inp, po_mask),
                )
                po_ev = [inp["evidence_strings"][i] for i in range(len(po_mask)) if po_mask[i]]
                po_rel = inp["reliabilities"][po_mask]

                rsf_out = self.model.forward_with_rsf(
                    evidence_strings=po_ev, reliabilities=po_rel, **po_kw)
                orf = self.model.forward_reference(**po_kw)

                po_logits = rsf_out["logits"]
                po_labels = inp["labels"][po_mask]
                po_attn = inp["attention_mask"][po_mask]
                risk_scores = rsf_out["risk_scores"]
                po_fm = fm[po_mask]
                po_rm = rm[po_mask]

                # Connector activations for CLSU
                Hc = rsf_out["H_fused"]
                Hr = orf["connector_activation"]
                if Hc is not None and po_fm.any():
                    Hc_forget = Hc[po_fm]
                if Hr is not None and po_fm.any():
                    Hr_forget = Hr[po_fm]
                if Hc is not None and po_rm.any():
                    Hc_retain = Hc[po_rm]
                if Hr is not None and po_rm.any():
                    Hr_retain = Hr[po_rm]

                if risk_scores is not None:
                    full_rs[po_mask] = risk_scores

            # ---- PD branch ----
            pd_logits = pd_labels = pd_attn = None
            if pm.any():
                pd_kw = dict(
                    input_ids=inp["input_ids"][pm],
                    attention_mask=inp["attention_mask"][pm],
                    pixel_values=self._filter_pixels(inp, pm),
                )
                pd_out = self.model.forward_with_rsf(
                    evidence_strings=[inp["evidence_strings"][i] for i in range(len(pm)) if pm[i]],
                    reliabilities=inp["reliabilities"][pm],
                    **pd_kw)
                pd_logits = pd_out["logits"]
                pd_labels = inp["labels"][pm]
                pd_attn = inp["attention_mask"][pm]

            # ---- 组合损失 ----
            la = {
                "risk_subspace": self.risk_subspace,
                "full_risk_scores": full_rs,
                "full_forget_mask": fm,
                "full_retain_mask": rm,
            }
            if po_logits is not None:
                la.update(
                    po_logits=po_logits, po_labels=po_labels, po_mask=po_attn,
                    po_risk_scores=risk_scores, po_forget_mask=po_fm, po_retain_mask=po_rm)
            if pd_logits is not None:
                la.update(pd_logits=pd_logits, pd_labels=pd_labels, pd_mask=pd_attn)
            if Hc_forget is not None:
                la["forget_H"] = Hc_forget
            if Hr_forget is not None:
                la["forget_H_ref"] = Hr_forget
            if Hc_retain is not None:
                la["retain_H"] = Hc_retain
            if Hr_retain is not None:
                la["retain_H_ref"] = Hr_retain

            total_loss, info = self.criterion(**la)

        did_backward = False
        if total_loss.requires_grad:
            self.scaler.scale(total_loss / self.grad_accum).backward()
            did_backward = True
        if step % self.grad_accum == 0 and (did_backward or self._has_any_grad()):
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.get_trainable_params(),
                                     self.tcfg.get("max_grad_norm", 1.0))
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()
        return total_loss, info

    # ================================================================
    # Helper: filter pixel_values by mask
    # ================================================================
    def _filter_pixels(self, inp, mask):
        pv = inp.get("pixel_values")
        if pv is None:
            return None
        if isinstance(pv, torch.Tensor) and pv.dim() >= 2:
            return pv[mask]
        return pv

    # ================================================================
    # Collect activations for subspace estimation
    # ================================================================
    @torch.no_grad()
    def _collect_activations(self):
        from src.data.datasets import prepare_model_inputs
        self.model.model.eval()
        self.model.rsf.eval()
        aa, ar, ac = [], [], []
        n = 0
        mx = self.scfg.get("max_collection_samples", 5000)
        for batch in self.train_loader:
            if not batch["forget_mask"].any():
                continue
            inp = prepare_model_inputs(batch, self.model.processor, self.model.tokenizer,
                                       self.tcfg["max_seq_length"], self.device)
            out = self.model.forward_current(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                pixel_values=inp.get("pixel_values"))
            H = out["connector_activation"]
            if H is None:
                continue
            _, rs, _, _ = self.model.compute_risk_scores(
                H, inp["evidence_strings"], inp["reliabilities"])
            h = self.model.pool_connector(H)
            fm = inp["forget_mask"]
            aa.append(h[fm].cpu())
            ar.append(rs[fm].cpu())
            ac.append(inp["reliabilities"][fm].cpu())
            n += fm.sum().item()
            if n >= mx:
                break
        return torch.cat(aa)[:mx], torch.cat(ar)[:mx], torch.cat(ac)[:mx]

    # ================================================================
    # Collect hard samples for feedback
    # ================================================================
    @torch.no_grad()
    def _collect_hard_samples(self):
        from src.data.datasets import prepare_model_inputs
        self.model.model.eval()
        self.model.rsf.eval()
        aa, ar, ac = [], [], []
        n = 0
        thr = self.lcfg.get("hard_sample_threshold", 0.3)
        for batch in self.train_loader:
            if not batch["forget_mask"].any():
                continue
            inp = prepare_model_inputs(batch, self.model.processor, self.model.tokenizer,
                                       self.tcfg["max_seq_length"], self.device)
            out = self.model.forward_current(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                pixel_values=inp.get("pixel_values"))
            H = out["connector_activation"]
            if H is None:
                continue
            _, rs, _, _ = self.model.compute_risk_scores(
                H, inp["evidence_strings"], inp["reliabilities"])
            h = self.model.pool_connector(H)
            fm = inp["forget_mask"]
            hf, rf, cf = h[fm], rs[fm], inp["reliabilities"][fm]
            if self.risk_subspace.is_fitted:
                e = self.risk_subspace.risk_energy(hf)
                hard = e > thr
                if hard.any():
                    aa.append(hf[hard].cpu())
                    ar.append(rf[hard].cpu())
                    ac.append(cf[hard].cpu())
                    n += hard.sum().item()
            else:
                aa.append(hf.cpu())
                ar.append(rf.cpu())
                ac.append(cf.cpu())
                n += hf.shape[0]
            if n >= self.scfg.get("max_collection_samples", 5000):
                break
        if aa:
            return torch.cat(aa), torch.cat(ar), torch.cat(ac)
        return torch.zeros(0, 4096), torch.zeros(0), torch.zeros(0)

    # ================================================================
    # Main training entry
    # ================================================================
    def train(self):
        t0 = time.time()
        logger.info("EviGuard v9 training: PO+PD backbone + RSF+CLSU+Feedback")
        logger.info("  lr=%s  lora_rank=%d  risk_amplify=%.2f",
                     self.tcfg["learning_rate"], self.cfg["lora"]["rank"],
                     self.lcfg.get("risk_amplify", 1.5))
        logger.info("  lambda_pd=%.2f  lambda_s=%.2f  lambda_orth=%.2f  lambda_cm=%.2f",
                     self.lcfg.get("lambda_pd", 1.0),
                     self.lcfg.get("lambda_s", 0.3),
                     self.lcfg.get("lambda_orth", 0.3),
                     self.lcfg.get("lambda_cm", 0.2))

        stage = (self.resume_state or {}).get("stage")
        if stage in ("s1_complete", "s2", "s2_complete", "done"):
            logger.info("Skipping Stage 1 because checkpoint indicates it already finished.")
        else:
            self.stage1_risk_calibration()
        self.stage2_selective_unlearning()

        logger.info("Training done in %.1f hours", (time.time() - t0) / 3600)
        final = Path(self.cfg["paths"]["checkpoint_dir"]) / "final"
        final.mkdir(parents=True, exist_ok=True)
        self.model.model.save_pretrained(str(final / "lora_model"))
        self.model.save_rsf(str(final / "rsf.pt"))
        self.risk_subspace.save(str(final / "risk_subspace.pt"))
        self._save_training_state_json({"stage": "done", "global_step": self.tcfg["total_steps"], "stage1_step": self.tcfg["stage1_steps"], "updated_at": time.time(), "final_dir": str(final)})
        logger.info("Final model → %s", final)
        return self.metrics
