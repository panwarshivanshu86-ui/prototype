# DemandIQ: promotion-aware demand forecasting for grocery stores

DemandIQ predicts how many units of each product a store will sell, turns the forecast into how much to order, and estimates how much discounts lift sales. Its value is measured by replaying past sales through a simulated store.

**Live app:** _add your Streamlit link here_ · **Data:** [Walmart M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (FOODS category, 4 California stores)

## Results

Backtest: 28 days (2016-04-25 to 2016-05-22), 5,748 FOODS product-store series in 4 California stores, each forecast made 7 days ahead.

| Measure | Value |
| --- | --- |
| Model error, WMAPE (P50) | 60.9% |
| Same-day-last-week rule, WMAPE | 78.9% |
| 28-day average rule, WMAPE | 66.6% |
| Actuals inside the P10–P90 range | 87% |

Inventory simulation (order each evening up to the next day's target):

| Ordering rule | Days with empty shelf | Demand served | Avg leftover units | Total cost ($) |
| --- | --- | --- | --- | --- |
| Same day last week | 25.1% | 68.5% | 1.3 | 81,520 |
| Model P50 | 36.9% | 57.6% | 0.4 | 106,102 |
| Model P80 | 13.8% | 84.3% | 1.5 | 44,404 |
| Model P90 | 7.2% | 91.6% | 2.4 | 31,117 |
| Model P95 | 3.7% | 95.4% | 3.5 | 26,753 |

Ordering to P90 instead of the same-day-last-week rule cuts empty-shelf days from 25.1% to 7.2%, at the cost of about 1 extra unit per product on the shelf. The P50 forecast has the lowest error but is the worst ordering rule: 42% of product-days sell nothing, so the median is often near 0.

**Discount finding:** in M5, weeks with a recorded price cut sold about half as much as the 4 weeks before, and price-increase weeks sold about 1.5 times as much. M5 prices are therefore not a clean promotion signal, and the discount-lift estimate comes out negative. The causal layer needs a dataset with real promotion flags.

## How it works

1. **Data:** the 3 M5 files, reshaped to one row per product, store and day.
2. **Features:** calendar, SNAP benefit-payment days, events, sales lags of 7 to 28 days, rolling averages, and price features (price vs usual price, discount flag, weekly price change).
3. **Models:** LightGBM quantile models for P10, P50, P80, P90 and P95, one global model for all products.
4. **Evaluation:** a 28-day time-based backtest, WMAPE against two simple baselines, and range coverage.
5. **Inventory simulation:** each ordering rule is replayed through a simulated store to count empty-shelf days, leftover stock and cost.
6. **Discount lift:** a fixed-effects regression per department that compares each product with itself.
7. **App:** a Streamlit dashboard with an overview, forecasts with reasons (SHAP values from LightGBM), reorder alerts and discount lift.

## Run it

**In Google Colab (recommended):** open `notebooks/demandiq_prototype_colab.ipynb`, point `DATA_DIR` at the folder holding the 3 M5 files, and run the cells. Start with `max_items=300`, then run the full version with `max_items=None`. The last cell downloads `artifacts.zip`.

**On your computer:**

```bash
pip install -r requirements.txt
python src/pipeline.py --data-dir data/raw --out-dir artifacts --max-items 300
streamlit run app.py
```

## Put the app online (Streamlit Community Cloud)

1. Unzip `artifacts.zip` into the `artifacts/` folder of this repo and commit it (the files are a few MB).
2. Go to share.streamlit.io, sign in with GitHub, choose this repo, and set the main file to `app.py`.
3. Copy the app's link into the top of this README and onto your resume.

## Project structure

```
demandiq/
├── app.py                     # the web app
├── src/pipeline.py            # every pipeline step, one function each
├── notebooks/demandiq_prototype_colab.ipynb
├── artifacts/                 # results the app reads (created by the pipeline)
├── data/raw/                  # M5 csv files (not committed)
└── requirements.txt
```

## Honest limits

- M5 is US data from 2011 to 2016. SNAP days stand in for salary days and US events for festivals; on Indian data the same pipeline would take salary days, festivals and IPL fixtures.
- M5 records sales, not true demand: on days a product was out of stock, sales show 0 even if people wanted it (censored demand).
- Stock levels in the app are simulated, because M5 has no stock data.
- Costs in the simulation use assumed values (lost profit 25% of price, holding 1% of price per day).
- The discount lift is a first estimate, and on M5 it is negative for the reason above.

## Next steps

Double ML for the discount effect, Optuna tuning, several backtest windows, a FastAPI service, plain-English explanations with Gemini, and a scheduled nightly run.
