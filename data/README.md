# Datasets

Five multivariate time series. The three benchmark series
are downloaded from TFB; the two variance sets are built from public daily
price data by the script in this directory. Both steps are below.

## From the TFB forecasting benchmark

`NN5,CzeLan,AQWan` can be downloaded from the TFB repository: 
[https://github.com/decisionintelligence/TFB](https://github.com/decisionintelligence/TFB),
and placed at: `data/forecasting/{NN5,CzeLan,AQWan}.csv`.

| file | N | steps | description |
|---|---|---|---|
| `NN5.csv` | 111 | 791 | daily cash withdrawals at UK ATMs, weekly seasonality |
| `CzeLan.csv` | 11 | 19,934 | hourly ecological channels at a Czech forest site: tree sap flow plus ten meteorological and soil-moisture covariates |
| `AQWan.csv` | 11 | 35,064 | hourly air quality at a Beijing station: PM2.5, PM10, SO2, NO2, CO, O3 and meteorological covariates |

CzeLan and AQWan are used in **first differences** and truncated to their first
10,000 steps. 

## Variance forecasting sets (constructed)

`build_rv_datasets.py` creates `data/rv_sectors9/` and `data/rv_largecap50_2021/`, each
holding `returns.npy`, `variances.npy` and a `meta.json` recording the tickers
kept and dropped, the date range and the estimator settings.

* **input** `X`: daily log returns `ln(C_t / C_{t-1})` of `N` assets, from
  split- and dividend-adjusted closes.
* **target** `y`: the within-day variance of the same assets, from that day's
  open/high/low/close with the Garman–Klass estimator.

| directory | N | days | period |
|---|---|---|---|
| `rv_sectors9` | 9 | 6,961 | 1999–2026, the nine original Select Sector SPDR ETFs |
| `rv_largecap50_2021` | 50 | 1,425 | 2021–2026, 50 large-capitalisation U.S. stocks |

### Dataset generation

```bash
pip install yfinance                    
python data/build_rv_datasets.py        # both, into data/rv_*/
python data/build_rv_datasets.py --only rv_sectors9
```

It writes into the directories `kvnn/data.py` reads from. 
