"""Pure-NumPy CLIP-Style Symmetric InfoNCE Dual-Encoder with Exact Analytical Backpropagation.

Implements:
  - Dual 2-layer tanh MLP projection heads mapping Vision (R^{d_v}) & Language (R^{d_t})
    onto a shared unit hypersphere S^{d_e - 1}
  - Learnable log-temperature scaling s = log(1 / tau)
  - Symmetric InfoNCE contrastive loss: 0.5 * (CE_{I->T} + CE_{T->I})
  - Exact analytical backpropagation through L2 normalization Jacobian:
      dL/du = (1 / r) * (g_uhat - <g_uhat, uhat> * uhat)
  - From-scratch AdamW optimizer with cosine learning-rate annealing
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ContrastiveHistory:
    epochs: list[int] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    train_r1: list[float] = field(default_factory=list)
    val_r1: list[float] = field(default_factory=list)
    temperature: list[float] = field(default_factory=list)


def _softmax(logits: np.ndarray, axis: int) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / np.sum(exp_l, axis=axis, keepdims=True)


def _l2_normalize_forward(u: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    norm_sq = np.sum(u * u, axis=1, keepdims=True)
    r = np.sqrt(norm_sq + eps)
    return u / r, r


def _l2_normalize_backward(g_uhat: np.ndarray, uhat: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Exact Jacobian-vector product for u -> u / sqrt(||u||^2 + eps)."""
    dot = np.sum(g_uhat * uhat, axis=1, keepdims=True)
    return (g_uhat - dot * uhat) / r


class CLIPContrastiveAligner:
    """From-scratch Dual-Encoder Contrastive Aligner trained with symmetric InfoNCE & AdamW."""

    def __init__(
        self,
        embed_dim: int = 48,
        hidden_dim: int = 96,
        init_temperature: float = 0.07,
        lr: float = 6e-3,
        weight_decay: float = 1e-3,
        epochs: int = 180,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.init_temperature = float(init_temperature)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        self.params_: dict[str, np.ndarray] = {}
        self.v_mean_: np.ndarray | None = None
        self.v_std_: np.ndarray | None = None
        self.t_mean_: np.ndarray | None = None
        self.t_std_: np.ndarray | None = None
        self.history_: ContrastiveHistory = ContrastiveHistory()
        self.fitted_: bool = False
        self._norm_eps = 1e-8

    def _init_params(self, d_v: int, d_t: int) -> None:
        rng = np.random.default_rng(self.seed)
        h = self.hidden_dim
        e = self.embed_dim
        self.params_ = {
            "wv1": rng.normal(0.0, np.sqrt(2.0 / (d_v + h)), size=(d_v, h)),
            "bv1": np.zeros((1, h), dtype=np.float64),
            "wv2": rng.normal(0.0, np.sqrt(2.0 / (h + e)), size=(h, e)),
            "bv2": np.zeros((1, e), dtype=np.float64),
            "wt1": rng.normal(0.0, np.sqrt(2.0 / (d_t + h)), size=(d_t, h)),
            "bt1": np.zeros((1, h), dtype=np.float64),
            "wt2": rng.normal(0.0, np.sqrt(2.0 / (h + e)), size=(h, e)),
            "bt2": np.zeros((1, e), dtype=np.float64),
            "logit_scale": np.array([np.log(1.0 / self.init_temperature)], dtype=np.float64),
        }

    def _standardize_v(self, v: np.ndarray) -> np.ndarray:
        assert self.v_mean_ is not None and self.v_std_ is not None
        return (np.asarray(v, dtype=np.float64) - self.v_mean_) / self.v_std_

    def _standardize_t(self, t: np.ndarray) -> np.ndarray:
        assert self.t_mean_ is not None and self.t_std_ is not None
        return (np.asarray(t, dtype=np.float64) - self.t_mean_) / self.t_std_

    def loss_and_grads(
        self,
        v_batch: np.ndarray,
        t_batch: np.ndarray,
        l2_reg: float = 0.0,
    ) -> tuple[float, dict[str, np.ndarray], np.ndarray]:
        """Forward pass + exact analytical backpropagation for symmetric InfoNCE loss.

        Args:
            v_batch: Standardized vision features (B, d_v).
            t_batch: Standardized text features (B, d_t).
            l2_reg: Optional L2 penalty included directly in objective (used for gradcheck).
        """
        p = self.params_
        bsz = v_batch.shape[0]

        # Vision tower forward
        zv1 = v_batch @ p["wv1"] + p["bv1"]
        hv1 = np.tanh(zv1)
        u_raw = hv1 @ p["wv2"] + p["bv2"]
        u_hat, r_u = _l2_normalize_forward(u_raw, self._norm_eps)

        # Text tower forward
        zt1 = t_batch @ p["wt1"] + p["bt1"]
        ht1 = np.tanh(zt1)
        z_raw = ht1 @ p["wt2"] + p["bt2"]
        z_hat, r_z = _l2_normalize_forward(z_raw, self._norm_eps)

        # Scaled cosine similarity matrix L = exp(s) * (U_hat @ Z_hat^T)
        scale = float(np.exp(np.clip(p["logit_scale"][0], -2.0, np.log(50.0))))
        sim = u_hat @ z_hat.T
        logits = scale * sim

        # Numerically stable symmetric cross-entropy
        p_row = _softmax(logits, axis=1)
        p_col = _softmax(logits, axis=0)
        diag_row = np.clip(np.diag(p_row), 1e-12, 1.0)
        diag_col = np.clip(np.diag(p_col), 1e-12, 1.0)
        ce_loss = 0.5 * (float(-np.mean(np.log(diag_row))) + float(-np.mean(np.log(diag_col))))

        reg_loss = 0.0
        if l2_reg > 0.0:
            for k in ("wv1", "wv2", "wt1", "wt2"):
                reg_loss += 0.5 * l2_reg * float(np.sum(p[k] * p[k]))
        total_loss = ce_loss + reg_loss

        # Backward through symmetric InfoNCE
        eye = np.eye(bsz, dtype=np.float64)
        g_logits = 0.5 / bsz * ((p_row - eye) + (p_col - eye))

        # Gradient w.r.t. log temperature s (zero when clipped at bounds)
        s_raw = float(p["logit_scale"][0])
        if -2.0 < s_raw < np.log(50.0):
            g_scale = np.array([float(np.sum(g_logits * logits))], dtype=np.float64)
        else:
            g_scale = np.zeros(1, dtype=np.float64)

        g_uhat = scale * (g_logits @ z_hat)
        g_zhat = scale * (g_logits.T @ u_hat)

        # Exact L2-normalization backprop
        g_uraw = _l2_normalize_backward(g_uhat, u_hat, r_u)
        g_zraw = _l2_normalize_backward(g_zhat, z_hat, r_z)

        # Vision MLP backprop
        g_wv2 = hv1.T @ g_uraw + l2_reg * p["wv2"]
        g_bv2 = np.sum(g_uraw, axis=0, keepdims=True)
        g_hv1 = g_uraw @ p["wv2"].T
        g_zv1 = g_hv1 * (1.0 - hv1 * hv1)
        g_wv1 = v_batch.T @ g_zv1 + l2_reg * p["wv1"]
        g_bv1 = np.sum(g_zv1, axis=0, keepdims=True)

        # Text MLP backprop
        g_wt2 = ht1.T @ g_zraw + l2_reg * p["wt2"]
        g_bt2 = np.sum(g_zraw, axis=0, keepdims=True)
        g_ht1 = g_zraw @ p["wt2"].T
        g_zt1 = g_ht1 * (1.0 - ht1 * ht1)
        g_wt1 = t_batch.T @ g_zt1 + l2_reg * p["wt1"]
        g_bt1 = np.sum(g_zt1, axis=0, keepdims=True)

        grads = {
            "wv1": g_wv1,
            "bv1": g_bv1,
            "wv2": g_wv2,
            "bv2": g_bv2,
            "wt1": g_wt1,
            "bt1": g_bt1,
            "wt2": g_wt2,
            "bt2": g_bt2,
            "logit_scale": g_scale,
        }
        return total_loss, grads, sim

    def encode_image(self, v: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("CLIPContrastiveAligner must be fitted before encode_image().")
        v_arr = np.asarray(v, dtype=np.float64)
        single = v_arr.ndim == 1
        if single:
            v_arr = v_arr[None, :]
        v_std = self._standardize_v(v_arr)
        p = self.params_
        h = np.tanh(v_std @ p["wv1"] + p["bv1"])
        u, _ = _l2_normalize_forward(h @ p["wv2"] + p["bv2"], self._norm_eps)
        return u[0] if single else u

    def encode_text(self, t: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("CLIPContrastiveAligner must be fitted before encode_text().")
        t_arr = np.asarray(t, dtype=np.float64)
        single = t_arr.ndim == 1
        if single:
            t_arr = t_arr[None, :]
        t_std = self._standardize_t(t_arr)
        p = self.params_
        h = np.tanh(t_std @ p["wt1"] + p["bt1"])
        z, _ = _l2_normalize_forward(h @ p["wt2"] + p["bt2"], self._norm_eps)
        return z[0] if single else z

    @staticmethod
    def _quick_r1(u_hat: np.ndarray, z_hat: np.ndarray) -> float:
        sim = z_hat @ u_hat.T
        preds = np.argmax(sim, axis=1)
        return float(np.mean(preds == np.arange(len(preds))))

    def fit(
        self,
        v_train: np.ndarray,
        t_train: np.ndarray,
        v_val: np.ndarray | None = None,
        t_val: np.ndarray | None = None,
    ) -> "CLIPContrastiveAligner":
        v_arr = np.asarray(v_train, dtype=np.float64)
        t_arr = np.asarray(t_train, dtype=np.float64)
        n, d_v = v_arr.shape
        d_t = t_arr.shape[1]
        if n != t_arr.shape[0] or n < 2:
            raise ValueError("v_train and t_train must have identical sample count N >= 2.")

        self.v_mean_ = np.mean(v_arr, axis=0, keepdims=True)
        self.v_std_ = np.maximum(np.std(v_arr, axis=0, keepdims=True), 1e-4)
        self.t_mean_ = np.mean(t_arr, axis=0, keepdims=True)
        self.t_std_ = np.maximum(np.std(t_arr, axis=0, keepdims=True), 1e-4)

        v_std = self._standardize_v(v_arr)
        t_std = self._standardize_t(t_arr)
        self._init_params(d_v, d_t)

        # AdamW state
        m_state = {k: np.zeros_like(val) for k, val in self.params_.items()}
        v_state = {k: np.zeros_like(val) for k, val in self.params_.items()}
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
        step = 0

        rng = np.random.default_rng(self.seed)
        self.history_ = ContrastiveHistory()
        self.fitted_ = True
        bsz = min(self.batch_size, n)

        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n)
            # Cosine annealing schedule
            lr_t = self.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(self.epochs, 1))))

            epoch_losses: list[float] = []
            for start in range(0, n, bsz):
                idx = perm[start : start + bsz]
                if len(idx) < 2:
                    continue
                loss, grads, _ = self.loss_and_grads(v_std[idx], t_std[idx], l2_reg=0.0)
                epoch_losses.append(loss)

                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for key, param in self.params_.items():
                    g = grads[key]
                    m_state[key] = beta1 * m_state[key] + (1.0 - beta1) * g
                    v_state[key] = beta2 * v_state[key] + (1.0 - beta2) * (g * g)
                    m_hat = m_state[key] / bc1
                    v_hat = v_state[key] / bc2

                    # Decoupled weight decay on matrix weights only
                    if key.startswith("w"):
                        param -= lr_t * self.weight_decay * param
                    param -= lr_t * m_hat / (np.sqrt(v_hat) + adam_eps)

                # Clamp temperature scale safely
                self.params_["logit_scale"][0] = float(np.clip(self.params_["logit_scale"][0], -1.5, np.log(40.0)))

            if epoch == 1 or epoch % max(1, self.epochs // 25) == 0 or epoch == self.epochs:
                u_tr = self.encode_image(v_arr)
                z_tr = self.encode_text(t_arr)
                tr_r1 = self._quick_r1(u_tr, z_tr)
                val_r1 = (
                    self._quick_r1(self.encode_image(v_val), self.encode_text(t_val))
                    if (v_val is not None and t_val is not None)
                    else tr_r1
                )
                tau = float(np.exp(-self.params_["logit_scale"][0]))
                self.history_.epochs.append(epoch)
                self.history_.loss.append(float(np.mean(epoch_losses)))
                self.history_.train_r1.append(tr_r1)
                self.history_.val_r1.append(val_r1)
                self.history_.temperature.append(tau)

        return self
