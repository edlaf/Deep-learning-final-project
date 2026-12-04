import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Strategy backtest — baseline risk model vs diffusion-filtered covariance

**Only the covariance matrix changes.** Everything else is the baseline notebook's own code, executed as-is from
`systematic_equity_strategy.ipynb` (top-100 universe, FF5 alphas, 21 features, ElasticNet/RF/XGBoost ensemble,
PyPortfolioOpt max-Sharpe / target-risk / target-return with 2% position and 25% sector caps, 10 bp costs, weekly
rebalancing, 2018-11 → 2020-11). The ML alphas are computed once and cached, so all risk models see identical alphas.

| risk model | definition (weekly scale) |
|---|---|
| **baseline (as coded)** | the notebook's `build_covariance_matrix`: pypfopt LW call fails (returns passed as prices) → 0.8·sample + 0.2·diag on 52 weekly returns |
| LW 52w (fixed) | what the notebook intended: Ledoit-Wolf on 52 weekly returns (`returns_data=True`) |
| LW 252d daily | Ledoit-Wolf on the last 252 daily returns × 5 |
| diffusion v1 (calibrated) | v1 one-step prediction, shrinkage α + vol scale k fitted on 2015-2018 validation |
| diffusion v2 (calibrated) | v2 (PSD factor head, QLIKE + GMV loss) one-step, calibrated on validation |

Diffusion matrices at week-end *t* are the ones stamped at the last trading day ≤ *t* (inputs ≤ that day only).""")

code("""import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
ROOT = Path.cwd()
while not (ROOT / 'src').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.strat.corr_matrix_filtering import backtest as bt
from src.strat.corr_matrix_filtering.config import Config, FIG_DIR
from src.strat.corr_matrix_filtering.data import load_universe_prices, daily_returns
FIG = FIG_DIR / 'backtest'; FIG.mkdir(parents=True, exist_ok=True)

t0 = time.time()
ns = bt.load_baseline_namespace()
alphas = bt.compute_alphas(ns)          # cached in data/backtest/
print(f'baseline namespace + alphas: {time.time()-t0:.0f}s | alphas {alphas.shape}, {alphas.index[0].date()} -> {alphas.index[-1].date()}')""")

code("""panel, _, _ = load_universe_prices(Config())
rets_d = daily_returns(panel)
assert set(rets_d.columns) == set(ns['weekly_returns'].columns), 'universe mismatch with the baseline notebook'
models = {
    'baseline (as coded)': bt.cov_baseline(ns),
    'LW 52w (fixed)': bt.cov_lw_fixed(ns),
    'LW 252d daily': bt.cov_lw_daily(rets_d),
    'diffusion v1 (calibrated)': bt.cov_from_daily_parquet('diffusion_v1_cal'),
    'diffusion v2 (calibrated)': bt.cov_from_daily_parquet('diffusion_v2'),
    'diffusion v3 on LW (k=10)': bt.cov_from_daily_parquet('diffusion_v3'),
    'diffusion v3 on LW (k=5)': bt.cov_from_daily_parquet('diffusion_v3_k5'),
    'diffusion v3 on LW (k=3)': bt.cov_from_daily_parquet('diffusion_v3_k3'),
}
import contextlib, io
results = {}
for name, f in models.items():
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):          # silence the baseline's fallback prints
        results[name] = bt.run_backtest_with_cov(ns, alphas, f, name)
    print(f'{name:28s} done in {time.time()-t0:.0f}s')""")

md("## Performance (same alphas, same optimiser, only Σ changes)")
code("""avg_rf = ns['ff_weekly']['RF'].mean() * 52
dts = results['baseline (as coded)']['max_sharpe'].index
mkt = ns['ff_weekly'].loc[dts, 'Mkt-RF'] + ns['ff_weekly'].loc[dts, 'RF']
mkt_df = pd.DataFrame({'return': mkt, 'equity': (1 + mkt).cumprod(), 'turnover': 0.0, 'cost': 0.0})

rows = []
for strat in bt.STRATEGIES:
    base = results['baseline (as coded)'][strat]['return']
    for name, res in results.items():
        m = ns['compute_performance_metrics'](res[strat], rf_annual=avg_rf)
        r = res[strat]['return']
        if name != 'baseline (as coded)':
            m['Sharpe diff z (JK-Memmel)'], m['p (Sharpe)'] = bt.sharpe_diff_test(r - avg_rf / 52, base - avg_rf / 52)
            m['ret diff t (NW)'], m['p (ret)'] = bt.paired_return_test(r, base)
        rows.append({'strategy': strat, 'risk model': name, **m})
m = ns['compute_performance_metrics'](mkt_df, rf_annual=avg_rf)
rows.append({'strategy': 'market', 'risk model': 'FF Mkt', **m})
perf = pd.DataFrame(rows).set_index(['strategy', 'risk model'])
perf.to_csv(FIG / 'backtest_performance.csv')
fmt = {'CAGR': '{:.2%}', 'Volatility': '{:.2%}', 'Sharpe': '{:.2f}', 'Sortino': '{:.2f}', 'Max Drawdown': '{:.2%}',
       'Calmar': '{:.2f}', 'Win Rate': '{:.1%}', 'Avg Turnover': '{:.3f}', 'Avg Cost (bps)': '{:.2f}',
       'Sharpe diff z (JK-Memmel)': '{:.2f}', 'p (Sharpe)': '{:.3f}', 'ret diff t (NW)': '{:.2f}', 'p (ret)': '{:.3f}'}
display(perf.style.format(fmt, na_rep='—'))""")

md("""### Risk-model quality inside the strategy
`target_risk` asks the optimiser for 15% annual vol *ex ante*. The closer the realised vol is to 15%, the better the
covariance forecasts the portfolio's risk. Same idea for max-Sharpe / target-return: ex-ante vs realised vol.""")
code("""rows = []
for name, res in results.items():
    r = {'risk model': name}
    for strat in bt.STRATEGIES:
        r[f'{strat} realised vol'] = res[strat]['return'].std() * np.sqrt(52)
    rows.append(r)
rv = pd.DataFrame(rows).set_index('risk model')
rv['|target_risk vol - 15%|'] = (rv['target_risk realised vol'] - 0.15).abs()
display(rv.style.format('{:.2%}'))""")

code("""fig, axes = plt.subplots(2, 3, figsize=(24, 10))
for j, strat in enumerate(bt.STRATEGIES):
    for name, res in results.items():
        eq = res[strat]['equity']
        axes[0, j].plot(eq.index, eq, label=name, lw=2 if 'diffusion v2' in name or 'baseline' in name else 1)
        axes[1, j].plot(eq.index, eq / eq.cummax() - 1, label=name, lw=1)
    axes[0, j].plot(mkt_df.index, mkt_df['equity'], 'k--', lw=1, label='market')
    axes[0, j].set_title(f'{strat}: equity'); axes[1, j].set_title(f'{strat}: drawdown')
axes[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / 'backtest_equity_drawdown.png', dpi=120, bbox_inches='tight'); plt.show()""")

code("""# Sharpe by strategy x risk model
sh = perf['Sharpe'].unstack('risk model').drop('market', errors='ignore')[list(results)]
ax = sh.plot.bar(figsize=(14, 5), rot=0); ax.axhline(0, c='k', lw=.6); ax.set_title('Sharpe ratio (2018-11 → 2020-11, net of costs)')
plt.savefig(FIG / 'backtest_sharpe.png', dpi=120, bbox_inches='tight'); plt.show()""")

md("## Discussion\n_(filled after looking at the results)_")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "dev", "display_name": "Python (dev)", "language": "python"}
nbf.write(nb, out)
print("written", out)
