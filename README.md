# Deep Learning Enhanced Systematic Equity Strategy

Baruch MFE — Deep Learning in Finance, final project.

- `final_project_assignment.md` — assignment brief
- `systematic_equity_strategy.ipynb` — baseline notebook (from the course repo)
- `data/` — FF5 factors + sector metadata; the price parquet is git-ignored (48 MB). Get it with:

```bash
curl -L https://raw.githubusercontent.com/omroot/DLinFinance-BaruchMFE2026/main/final_project/sp500_prices_with_metadata.parquet.zip -o data/prices.zip && unzip data/prices.zip -d data && rm data/prices.zip
```
