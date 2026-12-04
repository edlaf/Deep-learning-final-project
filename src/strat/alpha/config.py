"""Configuration of the deep-learning alpha model."""
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[2]
DATA_DIR = MODULE_DIR / "data"
MAT_DIR = DATA_DIR / "matrices"
CKPT_DIR = MODULE_DIR / "checkpoints"
FIG_DIR = MODULE_DIR / "figures"


@dataclass
class AlphaConfig:
    # ---- data (same universe / dates as the rest of the project) ----
    start_date: str = "2000-01-01"
    end_date: str = "2020-11-24"
    universe_top_n: int = 100
    universe_selection_end: str = "2018-11-01"
    beta_window: int = 252            # rolling FF5 regression (days), betas at t use days <= t
    corr_window: int = 63             # idio / raw correlation matrices (days)

    # ---- target ----
    horizon: int = 5                  # predict the next-`horizon`-day idiosyncratic return (5 = next week)
    demean_window: int = 60           # target = fwd idio return - horizon * mean(idio daily returns over the last
                                      # `demean_window` days, ending at t -> the predicted days are NOT included)

    # ---- splits (by decision date; train targets end before val starts) ----
    train_start: str = "2004-01-01"
    train_end: str = "2014-12-31"
    val_end: str = "2018-10-31"
    test_start: str = "2018-11-01"

    # ---- inputs ----
    n_time_tokens: int = 8            # per-stock history tokens ...
    time_stride: int = 5              # ... every 5 days -> last 40 trading days
    feat_clip: float = 5.0            # cross-sectional z-scores clipped at +-5
    feat_transform: str = "zscore"    # zscore | rankgauss (cross-sectional rank -> normal quantile; robust to fat tails)
    corr_input: str = "both"          # both: idio + raw-return correlation matrices | idio: idio only (CNN input and
                                      # every correlation-based feature computed on the idio matrix)
                                      # | idio_multi: idio 21d / 63d / 252d + differences 21-63, 63-252 into the CNN
    feature_set: str = "v1"           # v1: original 63 features | v2: + the baseline ML features at weekly horizons
    target_kind: str = "idio"         # idio: fwd 5d idio - trailing mean | ml_alpha: rolling FF alpha 5 days later (ML)
                                      # | ml_alpha_dm: ml_alpha - its trailing mean (forecast = prediction + trailing mean)
    drop_redundant: bool = False      # drop one feature of every pair with |corr| > 0.9 on train (see REDUNDANT)
    mkt_clip: float = 0.0             # clip standardised market features at +-mkt_clip (0 = off); test has |z| up to 18
    target_xs_demean: bool = False    # remove the cross-sectional mean of the target each day (rank IC ignores it)

    # ---- model ----
    d_model: int = 32
    n_blocks: int = 4                 # (intra-stock attn -> inter-stock attn -> linear) x n_blocks
    n_heads: int = 4
    head_dim: int = 8
    kv_latent: int = 16               # DeepSeek MLA latent dims
    q_latent: int = 16
    # attention type per block (a tuple is cycled over the blocks -> types alternate with depth):
    #   softmax | laplace | sigmoid | relu2 | topk (softmax over the k largest scores only)
    #   | diff (Differential Transformer) | mixed (one score function per head)
    intra_attention: Union[str, Tuple[str, ...]] = "laplace"
    inter_attention: Union[str, Tuple[str, ...]] = "sigmoid"
    head_kinds: Tuple[str, ...] = ("softmax", "laplace", "sigmoid", "topk")    # cycled over heads for 'mixed'
    topk: int = 10                    # keys kept per query (capped at the sequence length; intra has 9 tokens)
    topk_intra: int = 4
    cnn_channels: int = 16
    input_norm: bool = False          # GroupNorm inside the corr CNN + LayerNorm per input branch, small sector init
    gated_attn: bool = False          # Qwen gated attention: o <- o * sigmoid(W x) per head-dim, before the out proj
    qk_norm: bool = False             # Qwen3 QK-norm: RMSNorm on q and k per head
    dropout: float = 0.4
    feat_dropout: float = 0.2         # drop whole input features (per stock) during training

    # ---- training ----
    batch_dates: int = 16
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.05
    huber_delta: float = 1.0          # on the standardised target
    patience: int = 8
    # consensus (in-context) learning: every past time token also gets its realised target (+ a 'known' flag);
    # the target of the decision date is masked. A past target y(t') is known at t only if t' + horizon <= t.
    # Training also masks a random share of the known past targets and the model must predict every masked one.
    consensus: bool = False
    ctx_gap: int = 0                  # embargo: a past target is shown only if it ended >= ctx_gap days before t
                                      # (ctx_gap = horizon -> no shown target overlaps the current token's window)
    ctx_mask: float = 0.3             # share of known past targets masked (and predicted) during training
    aux_weight: float = 1.0           # loss weight of the masked past targets (current target weight = 1)
    # loss on (pred_t - mean of the model's own past predictions pred_{t-s}, ..., pred_{t-K s}) vs the target;
    # the current prediction is excluded from the mean. 0 = plain loss on pred_t. The signal is the same quantity.
    loss_rollpred: int = 0            # K past predictions
    rollpred_stride: int = 5          # s (days)
    select_on: str = "loss"
    keep_all: bool = False            # no early stopping: train all epochs, save every epoch's weights, test metrics per epoch           # early stopping / model selection on val: loss (Huber) | ic (rank IC fwd)
    seed: int = 42
    device: str = "auto"
