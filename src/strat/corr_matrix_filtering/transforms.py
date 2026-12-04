"""Matrix transforms: covariance <-> (log-vol, Fisher-z correlation) image, PSD repair."""
import numpy as np


def cov_to_vol_corr(C: np.ndarray, vol_floor: float = 1e-3):
    """C (..., n, n) -> vol (..., n), corr (..., n, n). Vol is floored, corr clipped to [-1, 1]."""
    n = C.shape[-1]
    var = np.diagonal(C, axis1=-2, axis2=-1)
    raw_vol = np.sqrt(np.clip(var, 0, None))
    vol = np.maximum(raw_vol, vol_floor)
    denom = np.maximum(raw_vol[..., :, None] * raw_vol[..., None, :], 1e-20)
    R = np.where(denom > 1e-16, C / denom, 0.0)
    R = np.clip(R, -1.0, 1.0)
    idx = np.arange(n)
    R[..., idx, idx] = 1.0
    return vol, R


def fisher_z(R: np.ndarray, clip: float = 0.995) -> np.ndarray:
    return np.arctanh(np.clip(R, -clip, clip))


def to_image(log_vol_std: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Pack (standardised log-vol on the diagonal, Fisher-z correlations off-diagonal) into one n x n image."""
    M = Z.copy()
    n = M.shape[-1]
    idx = np.arange(n)
    M[..., idx, idx] = log_vol_std
    return M


def nearest_corr(R: np.ndarray, eig_floor: float = 1e-4) -> np.ndarray:
    """Eigenvalue-clipping repair -> symmetric PSD matrix with unit diagonal."""
    R = 0.5 * (R + np.swapaxes(R, -1, -2))
    w, V = np.linalg.eigh(R)
    w = np.maximum(w, eig_floor)
    R = (V * w[..., None, :]) @ np.swapaxes(V, -1, -2)
    d = np.sqrt(np.diagonal(R, axis1=-2, axis2=-1))
    R = R / (d[..., :, None] * d[..., None, :])
    return 0.5 * (R + np.swapaxes(R, -1, -2))


def vol_corr_to_cov(vol: np.ndarray, R: np.ndarray) -> np.ndarray:
    return R * vol[..., :, None] * vol[..., None, :]


def image_to_cov(M: np.ndarray, lv_mean: float, lv_std: float, repair: bool = True):
    """Model output image -> (cov, vol, corr). Off-diagonal goes through tanh (Fisher-z -> rho)."""
    n = M.shape[-1]
    idx = np.arange(n)
    M = 0.5 * (M + np.swapaxes(M, -1, -2))
    log_vol = M[..., idx, idx] * lv_std + lv_mean
    vol = np.exp(log_vol)
    R = np.tanh(M)
    R[..., idx, idx] = 1.0
    if repair:
        R = nearest_corr(R)
    return vol_corr_to_cov(vol, R), vol, R


def triu_flat(C: np.ndarray, k: int = 0) -> np.ndarray:
    iu = np.triu_indices(C.shape[-1], k=k)
    return C[..., iu[0], iu[1]]


def untriu_flat(v: np.ndarray, n: int) -> np.ndarray:
    iu = np.triu_indices(n, k=0)
    out = np.zeros(v.shape[:-1] + (n, n), dtype=v.dtype)
    out[..., iu[0], iu[1]] = v
    out[..., iu[1], iu[0]] = v
    return out
