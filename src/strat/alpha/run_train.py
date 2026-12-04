"""Train one alpha configuration from the command line and save checkpoint + history.

    python -m src.strat.alpha.run_train altmix
"""
import sys

from .config import CKPT_DIR, AlphaConfig
from .dataset import load_alpha_data
from .train import get_device, save_checkpoint, train_model

RUNS = {
    # main model: attention types alternate across blocks, 'mixed' layers give each head its own score function,
    # top-k sparse attention (inter: 10 stocks, intra: 4 tokens); 8 small heads of dim 4
    "altmix": dict(n_heads=8, head_dim=4, head_kinds=("softmax", "laplace", "sigmoid", "topk"),
                   intra_attention=("mixed", "diff", "mixed", "topk"), inter_attention=("topk", "mixed", "diff", "mixed")),
}
# v2 inputs: rank-gauss features, redundant features dropped, market clip, cross-sectionally demeaned target,
# normalised input branches, model selection on val IC
NEW = dict(feat_transform="rankgauss", drop_redundant=True, mkt_clip=5.0, target_xs_demean=True, input_norm=True,
           select_on="ic")
SMALL = dict(d_model=16, n_blocks=2, n_heads=4, head_dim=4, kv_latent=8, q_latent=8, cnn_channels=8,
             head_kinds=("softmax", "laplace", "sigmoid", "topk"),
             intra_attention=("mixed", "diff"), inter_attention=("topk", "mixed"))
QWEN = dict(gated_attn=True, qk_norm=True)
RUNS.update({
    "altmix_v2in": {**RUNS["altmix"], **NEW},
    "altmix_v2in_qwen": {**RUNS["altmix"], **NEW, **QWEN},
    "small_do40": {**SMALL, **NEW, "dropout": 0.4},
    "small_do20": {**SMALL, **NEW, "dropout": 0.2},
    "small_qwen_do40": {**SMALL, **NEW, **QWEN, "dropout": 0.4},
    "small_qwen_do20": {**SMALL, **NEW, **QWEN, "dropout": 0.2},
    # consensus (in-context) learning: past realised targets as inputs, masked targets predicted
    "cons_small": {**SMALL, **NEW, "dropout": 0.2, "consensus": True, "ctx_gap": 5},
    "cons_small_L16": {**SMALL, **NEW, "dropout": 0.2, "consensus": True, "ctx_gap": 5, "n_time_tokens": 16},   # 80-day context
    "cons_small_qwen": {**SMALL, **NEW, **QWEN, "dropout": 0.2, "consensus": True, "ctx_gap": 5},
})
# keep_all runs: 20 epochs, no early stopping, every epoch saved, test metrics per epoch
ALL = dict(keep_all=True, epochs=20)
CONS = dict(consensus=True, ctx_gap=5)
RUNS.update({
    "all_small": {**SMALL, **NEW, **ALL, "dropout": 0.2},
    "all_cons": {**SMALL, **NEW, **ALL, **CONS, "dropout": 0.2},
    "all_cons_aux02": {**SMALL, **NEW, **ALL, **CONS, "dropout": 0.2, "aux_weight": 0.2},
    "all_cons_L16": {**SMALL, **NEW, **ALL, **CONS, "dropout": 0.2, "n_time_tokens": 16},
    "all_cons_qwen": {**SMALL, **NEW, **ALL, **CONS, **QWEN, "dropout": 0.2},
})
# ML target (rolling FF alpha 5 days later), all 70 features (= every baseline ML feature + ours)
MLT = dict(feature_set="v2", drop_redundant=False, target_kind="ml_alpha")
RUNS.update({
    "all_ml": {**SMALL, **NEW, **ALL, **MLT, "dropout": 0.2},
    # loss on pred_t - mean(pred_{t-5}, ..., pred_{t-20}) - real (current prediction excluded from the mean)
    "all_ml_rp": {**SMALL, **NEW, **ALL, **MLT, "dropout": 0.2, "loss_rollpred": 4},
    # same + consensus (past realised targets in context, masked targets predicted) + Qwen attention
    "all_ml_rp_consqwen": {**SMALL, **NEW, **ALL, **MLT, **CONS, **QWEN, "dropout": 0.2, "loss_rollpred": 4,
                           "corr_input": "idio_multi"},
})

if __name__ == "__main__":
    for tag in sys.argv[1:]:
        if (CKPT_DIR / f"alpha_{tag}.pt").exists():
            print("exists", tag); continue
        cfg = AlphaConfig(**RUNS[tag])
        data = load_alpha_data(cfg)
        print(f"===== {tag}")
        model, hist = train_model(data, cfg, get_device(cfg), tag=tag)
        save_checkpoint(model, cfg, f"alpha_{tag}")
        hist.to_csv(CKPT_DIR / f"alpha_{tag}_history.csv", index=False)
        print("saved", tag)
