"""Regularized Canonical Correlation Analysis (Reg-CCA) cross-modal baseline.

Solves the regularized cross-covariance SVD problem:
    M = (Sigma_vv + reg_v * I)^{-1/2} Sigma_vt (Sigma_tt + reg_t * I)^{-1/2} = A Lambda B^T
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, svd


def _inv_sqrt_psd(mat: np.ndarray, reg: float) -> np.ndarray:
    d = mat.shape[0]
    sym = 0.5 * (mat + mat.T) + reg * np.eye(d, dtype=np.float64)
    vals, vecs = eigh(sym)
    vals = np.maximum(vals, 1e-8)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def _l2_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


class RegularizedCCA:
    """Classical regularized CCA baseline mapping vision and text into a shared subspace."""

    def __init__(self, embed_dim: int = 32, reg_v: float = 0.15, reg_t: float = 0.15) -> None:
        self.embed_dim = int(embed_dim)
        self.reg_v = float(reg_v)
        self.reg_t = float(reg_t)
        self.v_mean_: np.ndarray | None = None
        self.t_mean_: np.ndarray | None = None
        self.wv_: np.ndarray | None = None
        self.wt_: np.ndarray | None = None
        self.canonical_corrs_: np.ndarray | None = None

    def fit(self, v_train: np.ndarray, t_train: np.ndarray) -> "RegularizedCCA":
        v = np.asarray(v_train, dtype=np.float64)
        t = np.asarray(t_train, dtype=np.float64)
        n = v.shape[0]
        self.v_mean_ = np.mean(v, axis=0, keepdims=True)
        self.t_mean_ = np.mean(t, axis=0, keepdims=True)

        vc = v - self.v_mean_
        tc = t - self.t_mean_
        cov_vv = (vc.T @ vc) / max(n - 1, 1)
        cov_tt = (tc.T @ tc) / max(n - 1, 1)
        cov_vt = (vc.T @ tc) / max(n - 1, 1)

        inv_v = _inv_sqrt_psd(cov_vv, self.reg_v)
        inv_t = _inv_sqrt_psd(cov_tt, self.reg_t)
        m_mat = inv_v @ cov_vt @ inv_t

        a_mat, s_vals, bt_mat = svd(m_mat, full_matrices=False)
        k = min(self.embed_dim, len(s_vals))
        self.wv_ = inv_v @ a_mat[:, :k]
        self.wt_ = inv_t @ bt_mat[:k, :].T
        self.canonical_corrs_ = s_vals[:k]
        return self

    def encode_image(self, v: np.ndarray) -> np.ndarray:
        assert self.v_mean_ is not None and self.wv_ is not None
        arr = np.asarray(v, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        proj = _l2_rows((arr - self.v_mean_) @ self.wv_)
        return proj[0] if single else proj

    def encode_text(self, t: np.ndarray) -> np.ndarray:
        assert self.t_mean_ is not None and self.wt_ is not None
        arr = np.asarray(t, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        proj = _l2_rows((arr - self.t_mean_) @ self.wt_)
        return proj[0] if single else proj
