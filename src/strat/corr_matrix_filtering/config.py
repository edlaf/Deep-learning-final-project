"""Configuration for the diffusion-based covariance / correlation filtering experiment."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR = MODULE_DIR / "data"
COV_DIR = DATA_DIR / "cov_daily"          # daily 5-day realized covariance matrices (parquet, one file / year)
CKPT_DIR = MODULE_DIR / "checkpoints"
FIG_DIR = MODULE_DIR / "figures"


@dataclass
class Config:
    # ---- data / universe (same rules as the baseline notebook) ----
    start_date: str = "2000-01-01"
    end_date: str = "2020-11-24"
    min_coverage: float = 0.8
    universe_top_n: int = 100
    universe_selection_end: str = "2018-11-01"   # liquidity ranked on data strictly before backtest start

    # ---- matrices ----
    week_window: int = 5                       # "one week" = last 5 trading days (noisy input / target)
    roll_windows: Tuple[int, ...] = (20, 63, 252)
    n_eig: int = 10                            # top eigenvalues used as global features
    history_weeks: int = 8                     # past weekly matrices for temporal attention
    corr_clip: float = 0.995                   # |rho| clip before Fisher-z (arctanh)
    vol_floor: float = 1e-3                    # daily vol floor (0.1%) before log

    # ---- splits (by date of the target window) ----
    train_end: str = "2014-12-31"
    val_end: str = "2018-10-31"
    test_start: str = "2018-11-01"             # = baseline backtest start

    # ---- run / head ----
    run_name: str = "v1"                       # prefix for checkpoints / figures
    head: str = "free"                         # 'free': symmetric image, rho = tanh (v1)
                                               # 'factor': R = normalise(B B' + diag(d))  -> PSD by construction
    n_factors: int = 10
    extra_inputs: bool = False        # also condition on the alpha model's inputs: per-stock features (as symmetric
                                      # pair maps), idio correlations 21/63/252d + differences, alpha market features
    pair_maps: int = 4                # k product maps u_i u_j and k sum maps v_i + v_j from the stock features
    n_stock_feat: int = 0             # set by build_dataset
    base: str = "none"                         # 'lw252': output = convex mix of Ledoit-Wolf(252d daily) and the
                                               # diffusion matrix, with learned per-date gates (v3)
    spec_floor: float = 0.02                   # floor on specific variance d_i (conditioning)

    # ---- model ----
    latent_ch: int = 4                         # latent = latent_ch x 25 x 25  (vs 5050 free params)
    enc_channels: Tuple[int, int, int] = (32, 48, 64)
    cond_ch: int = 32
    hist_ch: int = 16
    unet_channels: Tuple[int, int] = (48, 64)
    emb_dim: int = 64
    n_heads: int = 4
    head_dim: int = 8
    kv_latent: int = 16                        # DeepSeek MLA: low-rank KV compression dim
    q_latent: int = 16
    attention_kind: str = "laplace"            # 'laplace' (MEGA) or 'softmax'
    dropout: float = 0.1

    # ---- diffusion ----
    diffusion_steps: int = 20
    n_samples_eval: int = 16                   # posterior-mean estimate = average of K samples
    lambda_matrix: float = 1.0                 # weight of decoded (arctanh / log-vol) loss
    w_diag: float = 1.0                        # weight of log-vol loss vs correlation loss
    lambda_qlike: float = 0.0                  # QLIKE loss on the decoded covariance vs next-week realized cov
    lambda_gmv: float = 0.0                    # realised variance of the GMV portfolio built from the decoded cov

    # ---- training ----
    batch_size: int = 32
    ae_epochs: int = 30
    ae_lr: float = 2e-3
    diff_epochs: int = 40
    diff_lr: float = 1e-3
    weight_decay: float = 0.01                 # decoupled (AdamW / Muon), not applied to biases / norms
    optimizer: str = "muon"                    # 'muon' (Muon on hidden matrices + AdamW elsewhere) or 'adamw'
    compare_optimizers: bool = True            # also train the diffusion model with the other optimizer
    muon_lr: float = 0.02
    warmup_frac: float = 0.05                  # linear warm-up then cosine decay (per batch)
    min_lr_frac: float = 0.05
    val_r2_every: int = 2                      # val one-step R2 vs 'previous week' every k days of val
    patience: int = 10
    seed: int = 42
    device: str = "auto"
