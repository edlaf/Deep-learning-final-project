import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Deep-learning alpha: correlation-CNN + intra / inter-stock MLA attention

**Data** (`src/strat/alpha/data/`, built by `data_build.py`, everything at day *t* uses information ≤ *t*):
* `idio_returns.parquet` — daily FF5 residuals ε_t = r_t − rf_t − β_{t−1}ᵀf_t (rolling 252-day OLS, betas lagged one day)
* `matrices/idio_corr_63d`, `matrices/raw_corr_63d` — daily 63-day correlation matrices of residual / raw returns
* `features.parquet` — 63 stock features: momentum & reversal (1d…252d, 12-1), **(P − MA_k)/P** for k = 5…200,
  52-week high/low distance, RSI / MACD / Bollinger, realised / downside / Parkinson vol, skew, kurtosis, MAX/MIN,
  overnight vs intraday returns, liquidity (dollar volume, volume shock, Amihud), dividend yield, FF5 betas,
  FF alpha & R², **factor projection** (systematic return βᵀf over 5/20d), idiosyncratic returns / momentum / vol /
  share, sector-relative returns, correlation-structure features (mean corr, market-mode loading, idio centrality)
* `market_features.parquet` — 14 regime features (market returns / vol, FF factor returns, average correlation, top-eigenvalue share, dispersion)
* `targets.parquet` — forward idio return over h = 1, 5 days, trailing mean, target

**Target / loss.** target = (next-5-day idio return) − 5 × (mean daily idio return over the last 60 days, *not* including
the predicted days). Huber loss on the standardised target. The actual forecast of the forward idio return is
prediction + trailing mean — that is what is evaluated (IC vs the forward idio return).

**Model.** Correlation matrices → dilated CNN → per-stock embedding (structure token) · features at 8 dates (every 5 days)
→ linear layer → small dim (time tokens) · + sector & market embeddings → 4 × [intra-stock attention → inter-stock
attention → linear MLP], dropout 0.4 + 20% feature dropout. Attention = DeepSeek MLA (low-rank Q/KV latents) with
**8 small heads (dim 4)**; the score function **alternates across blocks** — intra: mixed → diff → mixed → top-k,
inter: top-k → mixed → diff → mixed — where a *mixed* layer gives each head its own function (softmax, Laplace,
sigmoid, top-k), *diff* = Differential Transformer, *top-k* = softmax over the k best keys only (10 stocks / 4 tokens).
Ablations: one single attention type everywhere (softmax / laplace / sigmoid / relu² / diff) and intra-laplace/inter-sigmoid.
AdamW (decoupled wd 0.05) + warm-up / cosine, early stopping on validation loss.

Splits: train 2004 → 2014, validation 2015 → 2018-10, **test 2018-11 → 2020-11**.""")

code("""import sys, time, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = Path.cwd()
while not (ROOT / 'src').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.strat.alpha.config import AlphaConfig, DATA_DIR, CKPT_DIR, FIG_DIR
from src.strat.alpha.dataset import load_alpha_data
from src.strat.alpha.models import AlphaNet, count_params
from src.strat.alpha.train import get_device, train_model, predict, evaluate, ridge_baseline, save_checkpoint
FIG_DIR.mkdir(parents=True, exist_ok=True); CKPT_DIR.mkdir(parents=True, exist_ok=True)
cfg = AlphaConfig()
device = get_device(cfg)
if not (DATA_DIR / 'features.parquet').exists():
    from src.strat.alpha.data_build import build; build(cfg)
data = load_alpha_data(cfg)
meta = json.loads((DATA_DIR / 'meta.json').read_text())
print(len(meta['stock_features']), 'stock features:', meta['stock_features'])
print(len(meta['market_features']), 'market features:', meta['market_features'])""")

md("## 1. Benchmarks")
code("""def signal_as_pred(sig, d):          # evaluate a raw signal s as the forecast (pred = s - trailing mean)
    return sig - data.trail[d]

res = {s: {} for s in ['val', 'test']}
preds = {s: {} for s in ['val', 'test']}
fi = {f: k for k, f in enumerate(data.feat_names)}
ridge_pred, ridge_a = ridge_baseline(data)
print('ridge alpha (picked on val IC):', ridge_a)
for s in ['val', 'test']:
    d = data.idx[s]
    preds[s]['trailing mean only'] = np.zeros_like(data.trail[d])
    preds[s]['reversal (-ret_5d)'] = signal_as_pred(-data.X[d][..., fi['ret_5d']] * 1e-2, d)
    preds[s]['idio momentum 12-1'] = signal_as_pred(data.X[d][..., fi['idio_mom_12_1']] * 1e-2, d)
    preds[s][f'ridge (all features, a={ridge_a})'] = ridge_pred(d)""")

md("## 2. Deep model + attention-type ablation")
code("""from src.strat.alpha.run_train import RUNS
MAIN = 'MAIN: alternating + mixed heads + top-k'
runs = {MAIN: ('altmix', RUNS['altmix']),
        'intra laplace / inter sigmoid': ('main', dict(intra_attention='laplace', inter_attention='sigmoid'))}
for k in ['softmax', 'laplace', 'sigmoid', 'relu2', 'diff']:
    runs[f'all-{k}'] = (f'all-{k}', dict(intra_attention=k, inter_attention=k))
hists, models = {}, {}
for name, (tag, kw) in runs.items():
    c = AlphaConfig(**kw)
    f = CKPT_DIR / f'alpha_{tag}.pt'
    t0 = time.time()
    if f.exists():
        m = AlphaNet(c, data.X.shape[-1], data.M.shape[-1], len(data.sector_names)).to(device)
        m.load_state_dict(torch.load(f, map_location=device)['model']); h = pd.read_csv(CKPT_DIR / f'alpha_{tag}_history.csv')
    else:
        print(f'===== {name}')
        m, h = train_model(data, c, device)
        save_checkpoint(m, c, f'alpha_{tag}'); h.to_csv(CKPT_DIR / f'alpha_{tag}_history.csv', index=False)
    hists[name], models[name] = h, m
    print(f'{name}: {count_params(m):,} params, best epoch {int(h.val_loss.idxmin())}, {time.time()-t0:.0f}s')
    for s in ['val', 'test']:
        preds[s][name] = predict(m, data, data.idx[s], device)""")

code("""fig, axes = plt.subplots(1, 3, figsize=(21, 4.5))
for name, h in hists.items():
    axes[0].plot(h.train_loss, '--'); axes[0].plot(h.val_loss, label=name)
    axes[1].plot(h['val_IC fwd'], label=name); axes[2].plot(h['val_R2 vs rolling mean'], label=name)
axes[0].set_title('Huber loss (dashed = train)'); axes[1].set_title('val rank IC (forecast vs fwd idio return)'); axes[2].set_title('val R² vs rolling mean')
axes[1].axhline(0, c='k', lw=.6); axes[2].axhline(0, c='k', lw=.6); axes[1].legend(fontsize=7)
plt.savefig(FIG_DIR / 'training_curves.png', dpi=120, bbox_inches='tight'); plt.show()""")

md("""## 3. Results
* **IC fwd** — mean daily Spearman correlation between the forecast (pred + trailing mean) and the realised next-5-day idio return; t-stat Newey-West
* **R² vs rolling mean** — 1 − SSE / SSE(predict the trailing mean), in target space (> 0 ⇔ better than the rolling mean)
* **LS decile** — top-minus-bottom decile forward 5-day idio return
* week-end rows use non-overlapping weekly decision dates (= the strategy's rebalancing days)""")
code("""tabs = {}
for s in ['val', 'test']:
    for label, rows in [('all days', None), ('week-ends', 'wk')]:
        d = data.idx[s]
        sel = np.isin(d, data.week_idx[s]) if rows else np.ones(len(d), bool)
        t = pd.DataFrame({k: evaluate(p[sel], data, d[sel], week_only=bool(rows)) for k, p in preds[s].items()}).T
        tabs[(s, label)] = t
        t.to_csv(FIG_DIR / f"alpha_metrics_{s}_{label.replace(' ', '_')}.csv")
        print(f'\\n=== {s.upper()} — {label} ({sel.sum()} dates) ===')
        display(t.sort_values('IC fwd', ascending=False).style.format('{:.4f}').background_gradient(subset=['IC fwd'], cmap='RdYlGn'))""")

code("""# cumulative IC on test + decile spread
d = data.idx['test']; dts = data.dates[d]
from scipy import stats
fig, axes = plt.subplots(1, 2, figsize=(20, 4.5))
show = [MAIN, f'ridge (all features, a={ridge_a})', 'reversal (-ret_5d)', 'trailing mean only']
for k in show:
    fc = preds['test'][k] + data.trail[d]
    ic = [stats.spearmanr(fc[t], data.fwd[d][t], nan_policy='omit')[0] for t in range(len(d))]
    axes[0].plot(dts, np.nancumsum(ic), label=k)
axes[0].set_title('test: cumulative daily rank IC'); axes[0].legend(fontsize=8); axes[0].axhline(0, c='k', lw=.6)
wk = np.isin(d, data.week_idx['test'])
fc = (preds['test'][MAIN] + data.trail[d])[wk]; fw = data.fwd[d][wk]
dec = np.full(10, 0.0)
for t in range(len(fc)):
    ok = np.isfinite(fw[t]); q = pd.qcut(fc[t, ok], 10, labels=False)
    dec += np.array([fw[t, ok][q == j].mean() for j in range(10)])
axes[1].bar(range(1, 11), dec / len(fc) * 1e4); axes[1].set_title('test week-ends: mean fwd 5d idio return by forecast decile (bp)')
plt.savefig(FIG_DIR / 'test_ic_deciles.png', dpi=120, bbox_inches='tight'); plt.show()""")

code("""# save predictions (forecast of the forward 5d idio return) for every val/test day -> strategy backtest
rows = []
for s in ['val', 'test']:
    d = data.idx[s]
    for name, tag in [(MAIN, 'dl_main'), (f'ridge (all features, a={ridge_a})', 'ridge')]:
        fc = preds[s][name] + data.trail[d]
        df = pd.DataFrame(fc, index=data.dates[d], columns=data.tickers).stack().rename('forecast').reset_index()
        df.columns = ['date', 'ticker', 'forecast']; df['model'] = tag
        rows.append(df)
pd.concat(rows).to_parquet(DATA_DIR / 'predictions.parquet')
print('saved predictions', DATA_DIR / 'predictions.parquet')""")

md("## 4. Discussion\n_(filled after looking at the results)_")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "dev", "display_name": "Python (dev)", "language": "python"}
nbf.write(nb, out)
print("written", out)
