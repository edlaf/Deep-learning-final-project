import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Correlation / covariance filtering — v2 (PSD factor head + QLIKE / GMV loss + calibration)

**What v1 showed** (`corr_matrix_filtering.ipynb`): the one-step diffusion prediction had the best element-wise L2
(R² vs previous week ≈ 0.40 on correlations) but was unusable in an optimiser: tiny / negative eigenvalues →
QLIKE ≈ 190 and a GMV portfolio with 32% vol (vs ≈ 20% for shrinkage estimators). Element-wise L2 does not see conditioning.

**v2 changes**
1. **PSD by construction** — the decoder outputs per-stock factor loadings *bᵢ* (k = 10) and a specific variance
   *dᵢ ≥ 0.02*: R = normalise(BBᵀ + diag(d)) → symmetric, unit diagonal, min eigenvalue ≥ minᵢ dᵢ/(|bᵢ|²+dᵢ).
   Still n(n+1)/2-consistent (only the upper triangle is used), vols stay on the diagonal (log-vol).
2. **Loss** = L2 on arctanh(ρ) + L2 on log-vol (as before) **+ QLIKE** (log det Σ + tr(Σ⁻¹S))/n **+ 0.25 × GMV**
   (realised variance of the minimum-variance portfolio built from Σ, normalised) — S = next-week realized covariance.
   QLIKE/GMV are what an optimiser cares about: they punish small eigenvalues that are too small.
3. **Calibration on validation only**: shrinkage of R toward I (α grid) and a scalar vol scale k (closed form
   argmin QLIKE = mean tr(Σ⁻¹S)/n), which fixes the Jensen bias of a log-vol regression (exp E[log σ] < √E[σ²]).

Same data, splits, architecture (CNN + temporal / axial MLA-Laplace attention + latent U-Net, 20 steps), Muon + warm-up/cosine.

**Note on the baseline risk model.** The baseline notebook intends Ledoit-Wolf, but calls
`CovarianceShrinkage(returns)` without `returns_data=True`: PyPortfolioOpt treats returns as prices, fails on every
week and the code falls back to `0.8·sample + 0.2·diag` on 52 weekly returns. That *as-coded* matrix is the reference here.""")

code("""import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = Path.cwd()
while not (ROOT / 'src').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.strat.corr_matrix_filtering.config import Config, CKPT_DIR, FIG_DIR
from src.strat.corr_matrix_filtering.features import build_dataset
from src.strat.corr_matrix_filtering.data import save_cov_parquet
from src.strat.corr_matrix_filtering.models import count_params, MatrixAutoencoder
from src.strat.corr_matrix_filtering.train import (get_device, train_autoencoder, train_diffusion, predict_images,
    save_checkpoint, load_checkpoint, evaluate_ae)
from src.strat.corr_matrix_filtering.transforms import image_to_cov, cov_to_vol_corr
from src.strat.corr_matrix_filtering.evaluate import (baseline_covs, forecast_metrics, summarize, postprocess, calibrate,
    qlike_optimal_scale, PREV, STRAT, LW52)

cfg = Config(run_name='v2', head='factor', n_factors=10, spec_floor=0.02, lambda_qlike=1.0, lambda_gmv=0.25,
             optimizer='muon', compare_optimizers=False)
cfg_v1 = Config()
RUN = cfg.run_name
FIG = FIG_DIR / RUN; FIG.mkdir(parents=True, exist_ok=True); CKPT_DIR.mkdir(parents=True, exist_ok=True)
device = get_device(cfg)
TRAIN = not (CKPT_DIR / f'{RUN}_corr_diffusion.pt').exists()
print('device', device, '| train:', TRAIN)
ds = build_dataset(cfg, save_parquet=False)""")

md("## 1. Training (AE then latent diffusion, both with L2 + QLIKE + GMV)")
code("""if TRAIN:
    t0 = time.time()
    ae, ae_hist = train_autoencoder(ds, cfg, device)
    print(f'AE: {(time.time()-t0)/60:.1f} min')
    t0 = time.time()
    model, diff, diff_hist = train_diffusion(ds, ae, cfg, device)
    print(f'diffusion: {(time.time()-t0)/60:.1f} min')
    save_checkpoint(ae, model, cfg, ds, name=f'{RUN}_corr_diffusion')
    pd.DataFrame(ae_hist).to_csv(CKPT_DIR / f'{RUN}_ae_history.csv', index=False)
    pd.DataFrame(diff_hist).to_csv(CKPT_DIR / f'{RUN}_diffusion_history.csv', index=False)
else:
    ae, model, diff = load_checkpoint(ds, cfg, device, name=f'{RUN}_corr_diffusion')
ae_hist = pd.read_csv(CKPT_DIR / f'{RUN}_ae_history.csv'); h = pd.read_csv(CKPT_DIR / f'{RUN}_diffusion_history.csv')
print(f'params: AE {count_params(ae):,}  diffusion {count_params(model):,}')
ae1, model1, diff1 = load_checkpoint(ds, cfg_v1, device, name='corr_diffusion')   # v1 for comparison""")

code("""fig, axes = plt.subplots(1, 4, figsize=(24, 4.5))
axes[0].plot(ae_hist.train, label='AE train'); axes[0].plot(ae_hist.val_loss, label='AE val')
axes[0].plot(h.train, '--', label='diff train'); axes[0].plot(h.val_loss, label='diff val'); axes[0].set_title('total loss')
axes[1].plot(h.val_off, label='corr arctanh L2'); axes[1].plot(h.val_diag, label='log-vol L2'); axes[1].set_title('val L2 components')
axes[2].plot(h.val_qlike, label='QLIKE'); axes[2].plot(h.val_gmv, label='GMV'); axes[2].set_title('val covariance losses')
axes[3].plot(h.val_R2_corr_vs_prev, label='R² corr'); axes[3].plot(h.val_R2_vol_vs_prev, label='R² log-vol'); axes[3].axhline(0, c='k', lw=.6)
axes[3].set_title('val R² vs previous week (one-step)')
for a in axes: a.legend(fontsize=8); a.set_xlabel('epoch')
plt.savefig(FIG / 'training_curves.png', dpi=120, bbox_inches='tight'); plt.show()
b = h.val_loss.idxmin(); print('best epoch', int(h.epoch[b])); print(h.iloc[b])""")

md("## 2. Predictions (one-step x0 on every val/test day; 16-sample average on week-ends) and baselines")
code("""def to_covs(images):
    return np.stack([image_to_cov(M.astype(np.float64), ds.lv_mean, ds.lv_std, repair=False)[0] for M in images])

raw = {}
for split in ['val', 'test']:
    d_idx = ds.idx[split]; t0 = time.time()
    e = {'v2 one-step': to_covs(predict_images(model, ae, diff, ds, d_idx, cfg, device, mode='onestep', bs=64)),
         'v1 one-step': to_covs(predict_images(model1, ae1, diff1, ds, d_idx, cfg_v1, device, mode='onestep', bs=64))}
    e.update(baseline_covs(ds, d_idx))
    raw[split] = e
    print(split, len(d_idx), f'{time.time()-t0:.0f}s')
S = {s: ds.C5[ds.idx[s] + cfg.week_window].astype(np.float64) for s in ['val', 'test']}
wk = {s: np.where(np.isin(ds.idx[s], ds.eval_idx[s]))[0] for s in ['val', 'test']}
t0 = time.time()
wk_k16 = {s: to_covs(predict_images(model, ae, diff, ds, ds.idx[s][wk[s]], cfg, device, n_samples=16)) for s in ['val', 'test']}
print(f'K=16 week-ends: {time.time()-t0:.0f}s')""")

md("## 3. Calibration on validation (shrinkage α toward I + vol scale k), applied unchanged to test")
code("""calib = {}
for name in ['v2 one-step', 'v1 one-step']:
    a, k, tab = calibrate(raw['val'][name], S['val'])
    calib[name] = (a, k)
    print(f'{name}: alpha={a}, k={k:.3f}'); display(tab.round(4))
# baselines get the same fair treatment: vol scale only (alpha = 0)
for name in [STRAT, LW52, 'LW 252d daily', 'realized 63d']:
    calib[name] = (0.0, qlike_optimal_scale(postprocess(raw['val'][name], 0.0), S['val']))
print({k: (a, round(kk, 3)) for k, (a, kk) in calib.items()})""")

code("""def assemble(split):
    e = dict(raw[split])
    for name, (a, k) in calib.items():
        e[f'{name} | calibrated (a={a}, k={k:.2f})'] = postprocess(raw[split][name], a, k)
    return e

mean_img = ds.imgs[cfg.week_window][ds.idx['train'] + cfg.week_window].mean(0)
MEAN = 'train mean (unconditional)'
per_date = {}
for split in ['val', 'test']:
    e = assemble(split)
    e[MEAN] = np.repeat(to_covs(mean_img[None]), len(ds.idx[split]), axis=0)
    per_date[split] = {k: forecast_metrics(v, S[split]) for k, v in e.items()}
REF = STRAT""")

md("""## 4. Results

Lower is better for losses; R² = 1 − L2(model)/L2(benchmark) (> 0 ⇔ better than the benchmark);
DM t < −2 ⇔ significantly lower loss (Newey-West, 10 lags). Reference = the strategy's covariance *as coded*.""")
code("""fmt = {c: '{:.4f}' for c in ['corr z-MSE', 'corr MAE', 'log-vol MSE', 'QLIKE']}
fmt.update({c: '{:.3f}' for c in ['R2 corr vs prev', 'R2 vol vs prev', 'R2 corr vs mean', 'R2 vol vs mean']})
fmt.update({c: '{:.2f}' for c in ['DM t vs prev (corr z-MSE)', 'DM t vs ref (corr z-MSE)', 'DM t vs ref (QLIKE)']})
fmt['GMV vol (ann.)'] = '{:.2%}'
low = ['corr z-MSE', 'corr MAE', 'log-vol MSE', 'QLIKE', 'GMV vol (ann.)']
high = ['R2 corr vs prev', 'R2 vol vs prev', 'R2 corr vs mean', 'R2 vol vs mean']
tables = {}
for split in ['val', 'test']:
    for label, rows in [('all days', None), ('week-ends only', wk[split])]:
        t = summarize(per_date[split], REF, PREV, MEAN, rows_sel=rows).sort_values('QLIKE')
        tables[(split, label)] = t
        t.to_csv(FIG / f"metrics_{split}_{label.replace(' ', '_')}.csv")
        print(f'\\n=== {split.upper()} — {label} ===')
        display(t.style.format(fmt, na_rep='—').highlight_min(subset=low, color='#c6efce').highlight_max(subset=high, color='#c6efce'))""")

code("""# sampling ablation (week-ends): one-step vs average of 16 DDIM samples, both calibrated with the one-step (alpha, k)
a, k = calib['v2 one-step']
rows = {}
for split in ['val', 'test']:
    for name, C_ in [('one-step', raw[split]['v2 one-step'][wk[split]]), ('K=16 samples', wk_k16[split])]:
        m = forecast_metrics(postprocess(C_, a, k), S[split][wk[split]]).mean()
        rows[(split, name)] = {'corr z-MSE': m['corr z-MSE'], 'log-vol MSE': m['log-vol MSE'], 'QLIKE': m['QLIKE'], 'GMV vol': np.sqrt(m['GMV var'] * 252)}
display(pd.DataFrame(rows).T.round(4))""")

code("""# headline plots on test
pdd = per_date['test']
names = [k for k in pdd if 'calibrated' in k] + ['v2 one-step', 'v1 one-step', STRAT, LW52, 'LW 252d daily', 'realized 63d', MEAN, PREV]
fig, axes = plt.subplots(1, 3, figsize=(24, 6))
q = pd.Series({k: pdd[k]['QLIKE'].mean() for k in names}).sort_values(ascending=False)
q = q[q < 0]   # drop exploding QLIKE (non-PSD / rank-deficient estimators) for readability
axes[0].barh(q.index, q.values); axes[0].set_title('test QLIKE (lower = better; exploding ones dropped)'); axes[0].set_xlim(q.min() - .1, q.max() + .1)
g = pd.Series({k: np.sqrt(pdd[k]['GMV var'].mean() * 252) for k in names}).sort_values(ascending=False)
axes[1].barh(g.index, g.values); axes[1].set_title('test GMV realised vol (ann.)'); axes[1].set_xlim(0, min(g.max(), .6))
r2 = pd.Series({k: 1 - pdd[k]['corr z-MSE'].mean() / pdd[PREV]['corr z-MSE'].mean() for k in names}).sort_values()
axes[2].barh(r2.index, r2.values, color=['tab:green' if v > 0 else 'tab:red' for v in r2.values]); axes[2].axvline(0, c='k', lw=.6)
axes[2].set_title('test R² corr vs previous week (arctanh L2)')
for ax in axes: ax.tick_params(axis='y', labelsize=8)
plt.tight_layout(); plt.savefig(FIG / 'test_headline.png', dpi=120, bbox_inches='tight'); plt.show()""")

code("""# eigen-spectra on a test day (COVID) — conditioning is the whole story
dts = ds.dates[ds.idx['test']]
i = int(np.argmin(np.abs(dts - pd.Timestamp('2020-03-13'))))
e = assemble('test')
v2cal = [k for k in e if k.startswith('v2 one-step | calibrated')][0]
fig, axes = plt.subplots(1, 4, figsize=(24, 5))
for ax, k in zip(axes[:3], ['v1 one-step', v2cal, STRAT]):
    ax.imshow(cov_to_vol_corr(e[k][i])[1], cmap='RdBu_r', vmin=-1, vmax=1); ax.set_title(k, fontsize=9); ax.axis('off')
for k in ['v1 one-step', 'v2 one-step', v2cal, STRAT, 'LW 252d daily']:
    axes[3].plot(np.sort(np.linalg.eigvalsh(cov_to_vol_corr(e[k][i])[1]))[::-1], label=k)
axes[3].set_yscale('log'); axes[3].set_title(f'correlation eigenvalues ({dts[i].date()})'); axes[3].legend(fontsize=7)
plt.savefig(FIG / 'test_spectrum_covid.png', dpi=120, bbox_inches='tight'); plt.show()""")

code("""# save calibrated filtered covariances (per-day scale) for every val/test day -> used by the strategy backtest
for name, out_name in [('v2 one-step', 'diffusion_v2'), ('v1 one-step', 'diffusion_v1_cal')]:
    a, k = calib[name]
    Cs = np.concatenate([postprocess(raw[s][name], a, k) for s in ['val', 'test']])
    ds_ = np.concatenate([ds.idx[s] for s in ['val', 'test']])
    save_cov_parquet(Cs, ds.dates[ds_], ds.tickers, name=out_name)
    print('saved', out_name, Cs.shape, f'(alpha={a}, k={k:.3f})')""")

md("## 5. Discussion\n_(filled after looking at the results)_")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "dev", "display_name": "Python (dev)", "language": "python"}
nbf.write(nb, out)
print("written", out)
