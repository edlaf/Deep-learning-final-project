import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Correlation / covariance filtering with a latent diffusion model

**Goal.** Replace the risk model's sample covariance with a *filtered* one: a diffusion model that maps a noisy,
recent covariance estimate (+ context) to next week's covariance.

| | definition (decision at the close of day *d*) |
|---|---|
| **noisy input** | realized covariance of the last 5 trading days *d-4..d* (the week before execution) — no forward bias |
| **clean target** | realized covariance of the next 5 trading days *d+1..d+5* |
| **conditioning** | 5d / 20d / 63d / 252d realized matrices, differences (5d−252d, 20d−252d), the last 8 weekly matrices (temporal attention), FF5 factor returns & vols, top-10 eigenvalues of the rolling correlation matrices, average correlation, log-vol level / dispersion |

**Parametrisation.** Each matrix is an *n×n image*: off-diagonal = arctanh(ρ) (Fisher z), diagonal = standardised log-vol.
Only the n(n+1)/2 = 5 050 upper-triangle entries are free (outputs are symmetrised). The last layer goes through
`tanh` for correlations; the loss is MSE on **arctanh(ρ)** for correlations and on **log-vol** for the diagonal.

**Model (latent diffusion).**
1. *Matrix autoencoder* (CNN, matrix treated as an image) : 1×100×100 → 4×25×25 latent (2 500 numbers) → symmetric matrix.
2. *Condition encoder* : CNN over the 7-channel input image + patchify-CNN over the last 8 weekly matrices followed by
   **temporal attention** + MLP over global features.
3. *Latent U-Net denoiser* (x0-prediction), **one shared network for the 20 diffusion steps**, step index as input,
   with **axial attention across the columns / rows** of the latent matrix.
4. All attention layers = multi-head attention with small heads (4×8) using the **DeepSeek MLA trick** (Q and KV are
   compressed to a 16-dim latent, then expanded per head) and the **Laplace attention function** (MEGA) instead of softmax.

Stocks are ordered by sector then hierarchical clustering (train data only) so the correlation image has block structure.

Splits (by date, no overlap between training targets and evaluation): train 2003-12 → 2014-12, validation 2015-01 → 2018-10,
**test 2018-11 → 2020-11** (= the baseline strategy's backtest window). Training uses every day; evaluation uses **every day** of val / test (≈960 / 515 days; 5-day targets overlap, so DM tests use Newey-West with 10 lags) plus a week-end-only table (the strategy's rebalancing days).

**Optimisation.** Muon (Newton–Schulz orthogonalised momentum) on hidden weight matrices / conv kernels + AdamW on biases, norms, embeddings and first/last layers; decoupled weight decay 0.01; linear warm-up (5%) + cosine LR decay stepped every batch; early stopping on validation. The diffusion model is also trained with plain AdamW for comparison and the better one on validation is kept.""")

code("""import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

ROOT = Path.cwd()
while not (ROOT / 'src').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.strat.corr_matrix_filtering.config import Config, CKPT_DIR, COV_DIR, FIG_DIR
from src.strat.corr_matrix_filtering.features import build_dataset
from src.strat.corr_matrix_filtering.data import load_cov_parquet, save_cov_parquet
from src.strat.corr_matrix_filtering.models import MatrixAutoencoder, CorrDiffusionModel, count_params
from src.strat.corr_matrix_filtering.train import (get_device, train_autoencoder, train_diffusion, predict_images,
    ae_reconstruct_targets, save_checkpoint, load_checkpoint, evaluate_ae)
from src.strat.corr_matrix_filtering.transforms import image_to_cov, cov_to_vol_corr
from src.strat.corr_matrix_filtering.evaluate import baseline_covs, forecast_metrics, summarize, dm_test, PREV

FIG_DIR.mkdir(parents=True, exist_ok=True); CKPT_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams['figure.figsize'] = (12, 5)
cfg = Config()
device = get_device(cfg)
TRAIN = not (CKPT_DIR / 'corr_diffusion.pt').exists()   # set True to force retraining
print('device:', device, '| train from scratch:', TRAIN)""")

md("## 1. Data and daily covariance matrices\nThe 5-day realized covariance is computed **every day** (window d-4..d) and saved as parquet (one file per year, upper triangle).")
code("""t0 = time.time()
ds = build_dataset(cfg, save_parquet=True)
print(f'built in {time.time()-t0:.0f}s')

C5_loaded, d_loaded, tk = load_cov_parquet(f'realized_{cfg.week_window}d')
print('parquet files:', sorted(p.name for p in (COV_DIR / f'realized_{cfg.week_window}d').glob('*.parquet'))[:3], '...')
print('reloaded:', C5_loaded.shape, '| max abs diff vs memory:',
      np.nanmax(np.abs(C5_loaded - ds.C5[~np.isnan(ds.C5[:, 0, 0])])))""")

code("""# Example matrices at the first test decision day
d = ds.eval_idx['test'][0]
titles = [f'noisy 5d (input, {ds.dates[d].date()})', '63d realized', '252d realized', 'TARGET: next 5d']
mats = [ds.imgs[5][d], ds.imgs[63][d], ds.imgs[252][d], ds.imgs[5][d + 5]]
bounds = np.where(np.array(ds.sectors[1:]) != np.array(ds.sectors[:-1]))[0] + 0.5
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, M, t in zip(axes, mats, titles):
    R = np.tanh(M); np.fill_diagonal(R, 1.0)          # off-diagonal of the image = arctanh(rho)
    im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
    for b in bounds: ax.axhline(b, c='k', lw=.3); ax.axvline(b, c='k', lw=.3)
    ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=.8, label='correlation')
plt.savefig(FIG_DIR / 'example_matrices.png', dpi=120, bbox_inches='tight'); plt.show()
print('feature list (global):', ds.glob_names)""")

md("## 2. Models")
code("""ae_tmp = MatrixAutoencoder(cfg, ds.n); dm_tmp = CorrDiffusionModel(cfg, ds.n, ds.glob.shape[1])
print(f'Autoencoder      : {count_params(ae_tmp):,} params')
print(f'Condition encoder: {count_params(dm_tmp.cond):,} params')
print(f'Latent U-Net     : {count_params(dm_tmp.unet):,} params')
print(f'free entries per matrix n(n+1)/2 = {ds.n*(ds.n+1)//2:,} ; latent size = {cfg.latent_ch*25*25:,}')
del ae_tmp, dm_tmp""")

md("""## 3. Training
Stage 1: autoencoder on target matrices. Stage 2: latent diffusion (AE frozen). Loss = latent MSE + λ·(arctanh-ρ MSE + log-vol MSE) on the decoded x0-prediction. Early stopping on validation.

Each epoch we also report the **out-of-sample R² vs the previous week** on validation: R² = 1 − SSE(model) / SSE(previous week's matrix), computed in loss space (arctanh ρ for correlations, log-vol for the diagonal). R² > 0 ⇔ lower L2 loss than just taking last week's value.""")
code("""if TRAIN:
    t0 = time.time()
    ae, ae_hist = train_autoencoder(ds, cfg, device)
    print(f'AE trained in {(time.time()-t0)/60:.1f} min, latent scale = {ae.latent_scale.item():.3f}')
    pd.DataFrame(ae_hist).to_csv(CKPT_DIR / 'ae_history.csv', index=False)
    opts = [cfg.optimizer] + ([o for o in ['muon', 'adamw'] if o != cfg.optimizer] if cfg.compare_optimizers else [])
    best_val = np.inf
    for opt_name in opts:
        t0 = time.time()
        m_, diff, h_ = train_diffusion(ds, ae, cfg, device, optimizer=opt_name)
        h_ = pd.DataFrame(h_); h_.to_csv(CKPT_DIR / f'diffusion_history_{opt_name}.csv', index=False)
        save_checkpoint(ae, m_, cfg, ds, name=f'corr_diffusion_{opt_name}')
        v = h_.val_loss.min()
        print(f'diffusion [{opt_name}] trained in {(time.time()-t0)/60:.1f} min, best val loss {v:.4f}')
        if v < best_val:
            best_val, model, best_opt = v, m_, opt_name
    save_checkpoint(ae, model, cfg, ds)
    (CKPT_DIR / 'best_optimizer.txt').write_text(best_opt)
else:
    ae, model, diff = load_checkpoint(ds, cfg, device)
best_opt = (CKPT_DIR / 'best_optimizer.txt').read_text()
print('selected optimizer (val loss):', best_opt)
ae_hist = pd.read_csv(CKPT_DIR / 'ae_history.csv')
diff_hists = {o: pd.read_csv(f) for o in ['muon', 'adamw'] if (f := CKPT_DIR / f'diffusion_history_{o}.csv').exists()}""")

code("""fig, axes = plt.subplots(1, 4, figsize=(24, 4.5))
axes[0].plot(ae_hist.train, label='train'); axes[0].plot(ae_hist.val_loss, label='val'); axes[0].set_title('Autoencoder loss')
for o, h in diff_hists.items():
    axes[1].plot(h.train, '--', label=f'{o} train'); axes[1].plot(h.val_loss, label=f'{o} val')
    axes[2].plot(h.val_off, label=f'{o} corr arctanh-MSE'); axes[2].plot(h.val_diag, ':', label=f'{o} log-vol MSE')
    axes[3].plot(h.val_R2_corr_vs_prev, label=f'{o} R² corr'); axes[3].plot(h.val_R2_vol_vs_prev, ':', label=f'{o} R² log-vol')
axes[1].set_title('Diffusion loss'); axes[2].set_title('Diffusion val L2 components'); axes[3].set_title('Val R² vs previous week (one-step)')
axes[3].axhline(0, c='k', lw=.6)
for a in axes: a.legend(fontsize=8); a.set_xlabel('epoch')
print(pd.DataFrame({o: h.iloc[h.val_loss.idxmin()][['epoch', 'val_loss', 'val_off', 'val_diag', 'val_R2_corr_vs_prev', 'val_R2_vol_vs_prev']] for o, h in diff_hists.items()}))
plt.savefig(FIG_DIR / 'training_curves.png', dpi=120, bbox_inches='tight'); plt.show()
print('AE reconstruction on test targets:', evaluate_ae(ae, ds, ds.idx['test'], cfg, device))""")

md("## 4. Filtered matrices on every validation / test day")
code("""def model_covs(images):   # raw (no PSD repair) -> L2 losses; forecast_metrics repairs for QLIKE / GMV
    return np.stack([image_to_cov(M.astype(np.float64), ds.lv_mean, ds.lv_std, repair=False)[0] for M in images])

# unconditional benchmark: mean target image over the training period
mean_img = ds.imgs[cfg.week_window][ds.idx['train'] + cfg.week_window].mean(0)
MEAN = 'train mean (unconditional)'


results = {}
for split in ['val', 'test']:
    d_idx = ds.idx[split]
    t0 = time.time()
    est = {}
    est[f'diffusion K={cfg.n_samples_eval}'] = model_covs(predict_images(model, ae, diff, ds, d_idx, cfg, device, n_samples=cfg.n_samples_eval))
    est['diffusion K=1'] = model_covs(predict_images(model, ae, diff, ds, d_idx, cfg, device, n_samples=1, seed=1))
    est['one-step x0 (no sampling)'] = model_covs(predict_images(model, ae, diff, ds, d_idx, cfg, device, mode='onestep'))
    est.update(baseline_covs(ds, d_idx))
    est[MEAN] = np.repeat(model_covs(mean_img[None]), len(d_idx), axis=0)
    est['oracle: AE(target) [upper bound]'] = model_covs(ae_reconstruct_targets(ae, ds, d_idx, device))
    S = ds.C5[d_idx + cfg.week_window].astype(np.float64)
    results[split] = {'est': est, 'per_date': {k: forecast_metrics(v, S) for k, v in est.items()}, 'd_idx': d_idx, 'S': S,
                      'wk_rows': np.where(np.isin(d_idx, ds.eval_idx[split]))[0]}
    print(f'{split}: {len(d_idx)} dates, {time.time()-t0:.0f}s')""")

md("""## 5. Results

Metrics vs the next-week realized matrix (lower is better everywhere):
* **corr z-MSE** — L2 loss on arctanh(ρ) (the training loss for correlations), **corr MAE** — mean |ρ̂ − ρ|
* **log-vol MSE** — L2 loss on log-vols
* **R² vs prev** = 1 − L2(model) / L2(previous week's matrix) → *is it better than just taking last week's value?* (R² > 0 ⇔ yes)
* **R² vs mean** = 1 − L2(model) / L2(train-period average matrix) → classic out-of-sample R²
* **QLIKE** — (log det Σ̂ + tr(Σ̂⁻¹S))/n, the standard robust loss for covariance forecasts with noisy proxies
* **GMV vol** — annualised realised vol (next week) of the global-minimum-variance portfolio built with Σ̂ — the economically relevant one for an optimiser
* **DM t** — Diebold–Mariano t-stat (Newey–West, 10 lags) vs the previous week / vs the baseline strategy's risk model (*LW 52w weekly*); t < −2 ⇒ significantly lower loss""")
code("""REF = 'LW 52w weekly (strategy)'
fmt = {c: '{:.4f}' for c in ['corr z-MSE', 'corr MAE', 'log-vol MSE', 'QLIKE']}
fmt.update({c: '{:.3f}' for c in ['R2 corr vs prev', 'R2 vol vs prev', 'R2 corr vs mean', 'R2 vol vs mean']})
fmt.update({c: '{:.2f}' for c in ['DM t vs prev (corr z-MSE)', 'DM t vs ref (corr z-MSE)', 'DM t vs ref (QLIKE)']})
fmt['GMV vol (ann.)'] = '{:.2%}'
low = ['corr z-MSE', 'corr MAE', 'log-vol MSE', 'QLIKE', 'GMV vol (ann.)']
high = ['R2 corr vs prev', 'R2 vol vs prev', 'R2 corr vs mean', 'R2 vol vs mean']
tables = {}
for split in ['val', 'test']:
    for label, rows in [('all days', None), ('week-ends only', results[split]['wk_rows'])]:
        tab = summarize(results[split]['per_date'], REF, PREV, MEAN, rows_sel=rows)
        tables[(split, label)] = tab
        tab.to_csv(FIG_DIR / f"metrics_{split}_{label.replace(' ', '_')}.csv")
        nd = len(results[split]['d_idx']) if rows is None else len(rows)
        print(f'\\n=== {split.upper()} — {label} ({nd} days) ===')
        display(tab.style.format(fmt, na_rep='—').highlight_min(subset=low, color='#c6efce').highlight_max(subset=high, color='#c6efce'))""")

code("""# the headline: L2 loss & R2 vs 'previous week' on the test set
split = 'test'
pdd = results[split]['per_date']
names = [f'diffusion K={cfg.n_samples_eval}', 'one-step x0 (no sampling)', 'diffusion K=1', 'realized 20d', 'realized 63d', 'LW 252d daily', REF, MEAN, PREV]
fig, axes = plt.subplots(1, 2, figsize=(18, 4.5))
for ax, (m, title) in zip(axes, [('corr z-MSE', 'correlations: R² vs previous week (arctanh L2)'), ('log-vol MSE', 'vols: R² vs previous week (log L2)')]):
    r2 = pd.Series({k: 1 - pdd[k][m].mean() / pdd[PREV][m].mean() for k in names}).sort_values()
    ax.barh(r2.index, r2.values, color=['tab:green' if v > 0 else 'tab:red' for v in r2.values]); ax.axvline(0, c='k', lw=.6); ax.set_title(title)
    for i, v in enumerate(r2.values): ax.text(v, i, f' {v:.3f}', va='center', fontsize=8)
plt.savefig(FIG_DIR / 'test_r2_vs_prev.png', dpi=120, bbox_inches='tight'); plt.show()""")

code("""# time series on the test window
split = 'test'
dts = ds.dates[results[split]['d_idx']]
show = [f'diffusion K={cfg.n_samples_eval}', 'one-step x0 (no sampling)', 'realized 63d', 'LW 252d daily', REF, PREV]
fig, axes = plt.subplots(1, 3, figsize=(20, 4.5))
for k in show:
    pdd = results[split]['per_date'][k]
    axes[0].plot(dts, pdd['corr z-MSE'].rolling(20).mean(), label=k)
    axes[1].plot(dts, pdd['log-vol MSE'].rolling(20).mean(), label=k)
    axes[2].plot(dts, np.sqrt(pdd['GMV var'].rolling(20).mean() * 252), label=k)
axes[0].set_title('corr arctanh L2 (20d avg)'); axes[1].set_title('log-vol L2 (20d avg)'); axes[2].set_title('GMV realised vol, ann. (20d avg)')
axes[2].set_yscale('log')
axes[0].legend(fontsize=8)
plt.savefig(FIG_DIR / 'test_timeseries.png', dpi=120, bbox_inches='tight'); plt.show()""")

code("""# matrices + eigen-spectrum on one test date (COVID crash week)
i = int(np.argmin(np.abs(dts - pd.Timestamp('2020-03-13'))))
names = [PREV, REF, f'diffusion K={cfg.n_samples_eval}']
fig, axes = plt.subplots(1, 5, figsize=(26, 5))
for ax, k in zip(axes, names):
    _, R = cov_to_vol_corr(results[split]['est'][k][i]); ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1); ax.set_title(k); ax.axis('off')
_, Rt = cov_to_vol_corr(results[split]['S'][i]); axes[3].imshow(Rt, cmap='RdBu_r', vmin=-1, vmax=1); axes[3].set_title(f'TARGET next 5d ({dts[i].date()})'); axes[3].axis('off')
for k in names + ['target']:
    Rk = Rt if k == 'target' else cov_to_vol_corr(results[split]['est'][k][i])[1]
    axes[4].plot(np.linalg.eigvalsh(Rk)[::-1][:20], 'o-', ms=3, label=k)
axes[4].set_yscale('log'); axes[4].set_title('top-20 eigenvalues of the correlation'); axes[4].legend(fontsize=8)
plt.savefig(FIG_DIR / 'test_matrices_covid.png', dpi=120, bbox_inches='tight'); plt.show()""")

code("""# save filtered covariances (per-day scale, PSD-repaired) for every val/test decision day, for the strategy backtest
k = f'diffusion K={cfg.n_samples_eval}'
from src.strat.corr_matrix_filtering.transforms import nearest_corr, vol_corr_to_cov
def _psd(C):
    v, R = cov_to_vol_corr(C)
    return vol_corr_to_cov(v, nearest_corr(R))
C_all = np.concatenate([_psd(results[s]['est'][k]) for s in ['val', 'test']])
d_all = np.concatenate([results[s]['d_idx'] for s in ['val', 'test']])
save_cov_parquet(C_all, ds.dates[d_all], ds.tickers, name='diffusion_filtered')
print('saved', C_all.shape, 'to', COV_DIR / 'diffusion_filtered')""")

md("## 6. Discussion\n_(filled after looking at the results)_")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "dev", "display_name": "Python (dev)", "language": "python"}
nbf.write(nb, out)
print("written", out)
