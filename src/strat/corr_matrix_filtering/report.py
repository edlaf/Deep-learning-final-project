"""Compact comparison of the saved results (run after the notebook).

    python -m src.strat.corr_matrix_filtering.report
"""
import pandas as pd

from .config import CKPT_DIR, FIG_DIR

COLS = ["corr z-MSE", "R2 corr vs prev", "R2 corr vs mean", "log-vol MSE", "R2 vol vs prev", "R2 vol vs mean",
        "QLIKE", "GMV vol (ann.)", "DM t vs prev (corr z-MSE)", "DM t vs ref (corr z-MSE)", "DM t vs ref (QLIKE)"]


def load_tables():
    out = {}
    for split in ["val", "test"]:
        for label in ["all_days", "week-ends_only"]:
            f = FIG_DIR / f"metrics_{split}_{label}.csv"
            if f.exists():
                out[(split, label)] = pd.read_csv(f, index_col=0)
    return out


def training_summary() -> pd.DataFrame:
    rows = {}
    for f in sorted(CKPT_DIR.glob("diffusion_history_*.csv")):
        h = pd.read_csv(f)
        b = h.loc[h.val_loss.idxmin()]
        rows[f.stem.replace("diffusion_history_", "")] = {
            "epochs run": len(h), "best epoch": int(b.epoch), "val loss": b.val_loss,
            "val corr L2": b.val_off, "val log-vol L2": b.val_diag,
            "val R2 corr vs prev": b.val_R2_corr_vs_prev, "val R2 vol vs prev": b.val_R2_vol_vs_prev}
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format)
    print("=== Diffusion training (best validation epoch) ===")
    print(training_summary().to_string())
    for (split, label), t in load_tables().items():
        print(f"\n=== {split.upper()} — {label} ===")
        print(t[[c for c in COLS if c in t.columns]].sort_values("corr z-MSE").to_string())


if __name__ == "__main__":
    main()
