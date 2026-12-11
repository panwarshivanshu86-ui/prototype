"""DemandIQ prototype pipeline.

Runs the whole prototype on the Walmart M5 files:
load -> reshape -> features -> quantile models -> evaluation ->
inventory simulation -> discount lift -> explanations -> files for the app.

Every function does one step, so you can run them one at a time in the
notebook and look at the output in between.

Run everything from the command line:
    python src/pipeline.py --data-dir data/raw --out-dir artifacts
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
@dataclass
class Config:
    data_dir: str = "data/raw"
    out_dir: str = "artifacts"
    category: str = "FOODS"                      # closest to quick commerce
    stores: list = field(default_factory=lambda: ["CA_1", "CA_2", "CA_3", "CA_4"])
    max_items: int | None = None                 # e.g. 300 for a fast first run
    history_days: int = 800                      # last ~2 years is enough and saves RAM
    test_days: int = 28                          # the backtest period
    quantiles: tuple = (0.1, 0.5, 0.8, 0.9, 0.95)
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 63
    margin_pct: float = 0.25                     # profit lost per unit not sold (share of price)
    holding_pct_per_day: float = 0.01            # cost of keeping one unit for a day (share of price)
    seed: int = 42


# Features the model sees. All lags are 7 days or more, so each forecast
# only uses information that was available 7 days earlier. That makes the
# backtest honest for a forecast made a week ahead.
CAT_FEATURES = ["item_id", "dept_id", "store_id"]
NUM_FEATURES = [
    "wday", "month", "day_of_month", "is_weekend", "wday_sin", "wday_cos",
    "snap", "has_event", "event_type_code",
    "lag_7", "lag_14", "lag_28", "rmean_7", "rmean_28", "rstd_28",
    "sell_price", "price_ratio", "is_discount", "price_change_wk",
]
FEATURES = CAT_FEATURES + NUM_FEATURES


# ---------------------------------------------------------------------------
# 1. Load and reshape
# ---------------------------------------------------------------------------
def load_raw(cfg: Config):
    """Read the 3 M5 files, keeping only the category and stores we need."""
    d = Path(cfg.data_dir)
    sales = pd.read_csv(d / "sales_train_evaluation.csv")
    sales = sales[(sales["cat_id"] == cfg.category) & (sales["store_id"].isin(cfg.stores))]
    if cfg.max_items:
        keep = sorted(sales["item_id"].unique())[: cfg.max_items]
        sales = sales[sales["item_id"].isin(keep)]
    calendar = pd.read_csv(d / "calendar.csv")
    prices = pd.read_csv(d / "sell_prices.csv")
    prices = prices[prices["store_id"].isin(cfg.stores) & prices["item_id"].isin(sales["item_id"].unique())]
    return sales.reset_index(drop=True), calendar, prices


def to_long(sales: pd.DataFrame, calendar: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Wide (one column per day) -> long (one row per product, store and day)."""
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    day_cols = day_cols[-cfg.history_days:]
    id_cols = ["id", "item_id", "dept_id", "store_id", "state_id"]
    long = sales[id_cols + day_cols].melt(id_vars=id_cols, var_name="d", value_name="sales")
    long["sales"] = long["sales"].astype(np.float32)

    cal = calendar[["d", "date", "wm_yr_wk", "wday", "month", "event_type_1",
                    "snap_CA", "snap_TX", "snap_WI"]].copy()
    cal["date"] = pd.to_datetime(cal["date"])
    long = long.merge(cal, on="d", how="left")

    # SNAP flag for the store's own state (food-benefit payment days)
    long["snap"] = np.select(
        [long["state_id"] == "CA", long["state_id"] == "TX", long["state_id"] == "WI"],
        [long["snap_CA"], long["snap_TX"], long["snap_WI"]], 0).astype(np.int8)
    long = long.drop(columns=["snap_CA", "snap_TX", "snap_WI"])
    return long


def add_prices(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Join weekly prices and build price features.

    Rows with no price are days before the product was on sale,
    so they are dropped (their 0 sales are not real demand).
    """
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    long = long[long["sell_price"].notna()].copy()
    g = long.groupby("id")["sell_price"]
    long["price_ratio"] = (long["sell_price"] / g.transform("median")).astype(np.float32)
    wk = (long[["id", "wm_yr_wk", "sell_price"]].drop_duplicates(["id", "wm_yr_wk"])
          .sort_values(["id", "wm_yr_wk"]))
    wg = wk.groupby("id")["sell_price"]
    wk["price_change_wk"] = wg.pct_change().fillna(0).astype(np.float32)
    # A discount = at least 5% below the highest price of the previous 8 weeks.
    # Comparing with recent prices (not the all-time median) avoids calling
    # old, pre-inflation prices "discounts".
    recent_max = wg.transform(lambda s: s.shift(1).rolling(8, min_periods=1).max())
    wk["is_discount"] = (wk["sell_price"] < 0.95 * recent_max).astype(np.int8)
    long = long.merge(wk[["id", "wm_yr_wk", "price_change_wk", "is_discount"]], on=["id", "wm_yr_wk"], how="left")
    long["sell_price"] = long["sell_price"].astype(np.float32)
    return long


# ---------------------------------------------------------------------------
# 2. Features
# ---------------------------------------------------------------------------
def add_features(long: pd.DataFrame) -> pd.DataFrame:
    df = long.sort_values(["id", "date"]).reset_index(drop=True)

    # Calendar
    df["day_of_month"] = df["date"].dt.day.astype(np.int8)
    df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(np.int8)
    df["wday_sin"] = np.sin(2 * np.pi * df["wday"] / 7).astype(np.float32)
    df["wday_cos"] = np.cos(2 * np.pi * df["wday"] / 7).astype(np.float32)
    df["has_event"] = df["event_type_1"].notna().astype(np.int8)
    df["event_type_code"] = df["event_type_1"].map(
        {"Sporting": 1, "Cultural": 2, "National": 3, "Religious": 4}).fillna(0).astype(np.int8)

    # Lags and rolling stats, always per product-store (groupby "id"),
    # so one product's history never leaks into another's.
    g = df.groupby("id")["sales"]
    for lag in (7, 14, 28):
        df[f"lag_{lag}"] = g.shift(lag).astype(np.float32)
    shifted = g.shift(7)  # shift first, then roll: today's sales never enter the feature
    sg = shifted.groupby(df["id"])
    df["rmean_7"] = sg.transform(lambda s: s.rolling(7).mean()).astype(np.float32)
    df["rmean_28"] = sg.transform(lambda s: s.rolling(28).mean()).astype(np.float32)
    df["rstd_28"] = sg.transform(lambda s: s.rolling(28).std()).astype(np.float32)

    for c in CAT_FEATURES:
        df[c] = df[c].astype("category")
    # The first 34 days of each series have no full history yet
    df = df[df["rmean_28"].notna()].reset_index(drop=True)
    return df


def split(df: pd.DataFrame, cfg: Config):
    """Time-based split: everything before the last `test_days` days is training."""
    test_start = df["date"].max() - pd.Timedelta(days=cfg.test_days - 1)
    train = df[df["date"] < test_start]
    test = df[df["date"] >= test_start]
    return train, test


# ---------------------------------------------------------------------------
# 3. Models and metrics
# ---------------------------------------------------------------------------
def wmape(actual, forecast) -> float:
    """Total absolute error divided by total sales. Works with zero-sales days."""
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    return float(np.abs(actual - forecast).sum() / max(actual.sum(), 1e-9))


def train_quantile_models(train: pd.DataFrame, cfg: Config) -> dict:
    """One LightGBM model per quantile. P50 = most likely, P90 = high case."""
    models = {}
    for q in cfg.quantiles:
        m = lgb.LGBMRegressor(
            objective="quantile", alpha=q,
            n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=cfg.seed, verbose=-1)
        m.fit(train[FEATURES], train["sales"], categorical_feature=CAT_FEATURES)
        models[q] = m
        print(f"  trained P{int(q * 100)}")
    return models


def qcol(q: float) -> str:
    return f"p{int(round(q * 100))}"


def predict(models: dict, test: pd.DataFrame) -> pd.DataFrame:
    out = test[["id", "item_id", "dept_id", "store_id", "date", "sales",
                "sell_price", "is_discount", "lag_7", "rmean_28"]].copy()
    out = out.rename(columns={"sales": "actual", "lag_7": "naive_7", "rmean_28": "avg_28"})
    for c in ["item_id", "dept_id", "store_id"]:
        out[c] = out[c].astype(str)
    preds = {q: np.clip(m.predict(test[FEATURES]), 0, None) for q, m in models.items()}
    # Keep the quantiles in order (P10 <= P50 <= ... ) even if two models cross slightly
    stacked = np.sort(np.vstack([preds[q] for q in sorted(preds)]), axis=0)
    for i, q in enumerate(sorted(preds)):
        out[qcol(q)] = stacked[i].astype(np.float32)
    return out


def evaluate(fc: pd.DataFrame) -> dict:
    m = {
        "wmape_model_p50": wmape(fc["actual"], fc["p50"]),
        "wmape_seasonal_naive": wmape(fc["actual"], fc["naive_7"]),
        "wmape_avg_28": wmape(fc["actual"], fc["avg_28"]),
    }
    if "p10" in fc and "p90" in fc:
        inside = (fc["actual"] >= fc["p10"]) & (fc["actual"] <= fc["p90"])
        m["coverage_p10_p90"] = float(inside.mean())
    m["n_series"] = int(fc["id"].nunique())
    m["test_start"] = str(fc["date"].min().date())
    m["test_end"] = str(fc["date"].max().date())
    return m


# ---------------------------------------------------------------------------
# 4. Inventory simulation
# ---------------------------------------------------------------------------
def simulate_inventory(fc: pd.DataFrame, policy_col: str, cfg: Config) -> dict:
    """Replay the test period through a simple store.

    Each evening the store orders enough to bring stock up to tomorrow's
    target (the forecast in `policy_col`). The order arrives next morning.
    Customers buy what M5 says they bought, but never more than the shelf holds.
    """
    wide_actual = fc.pivot(index="id", columns="date", values="actual").to_numpy()
    wide_target = np.round(fc.pivot(index="id", columns="date", values=policy_col).to_numpy())
    wide_price = fc.pivot(index="id", columns="date", values="sell_price").to_numpy()
    wide_target = np.nan_to_num(wide_target, nan=0.0)
    wide_actual = np.nan_to_num(wide_actual, nan=0.0)
    wide_price = np.nan_to_num(wide_price, nan=np.nanmean(wide_price))

    n, days = wide_actual.shape
    stock = wide_target[:, 0].copy()          # start the period stocked to day 1's target
    sold = np.zeros((n, days)); lost = np.zeros((n, days)); left = np.zeros((n, days))
    for t in range(days):
        sold[:, t] = np.minimum(stock, wide_actual[:, t])
        lost[:, t] = wide_actual[:, t] - sold[:, t]
        stock = stock - sold[:, t]
        left[:, t] = stock
        if t + 1 < days:
            stock = stock + np.maximum(0, wide_target[:, t + 1] - stock)

    demand = wide_actual.sum()
    lost_cost = (lost * wide_price * cfg.margin_pct).sum()
    hold_cost = (left * wide_price * cfg.holding_pct_per_day).sum()
    return {
        "policy": policy_col,
        "stockout_rate": float((lost > 0).mean()),        # share of product-days with lost sales
        "fill_rate": float(sold.sum() / max(demand, 1e-9)),
        "avg_leftover_units": float(left.mean()),
        "lost_units": float(lost.sum()),
        "lost_sales_cost": float(lost_cost),
        "holding_cost": float(hold_cost),
        "total_cost": float(lost_cost + hold_cost),
    }


def run_simulations(fc: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    policies = ["naive_7"] + [qcol(q) for q in cfg.quantiles if q >= 0.5]
    rows = [simulate_inventory(fc, p, cfg) for p in policies]
    res = pd.DataFrame(rows)
    res["policy_name"] = res["policy"].map(
        lambda p: "Seasonal naive (same day last week)" if p == "naive_7" else f"Model {p.upper()}")
    return res


# ---------------------------------------------------------------------------
# 5. Discount lift (first estimate; the full Double ML version is Part 9)
# ---------------------------------------------------------------------------
def discount_lift(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate how much a discount lifts sales, per department.

    Fixed-effects regression: compare each product with itself
    (subtract its own average), and control for weekday, month, SNAP, events
    and the time trend.
    The discount effect is the coefficient on is_discount, shown as a % lift.
    """
    from sklearn.linear_model import LinearRegression

    d = df[["id", "dept_id", "sales", "is_discount", "wday", "month", "snap", "has_event", "date"]].copy()
    d["trend"] = (d["date"] - d["date"].min()).dt.days / 365.0
    d["dept_id"] = d["dept_id"].astype(str)
    # Only products whose price actually changes have a discount effect to measure
    varies = d.groupby("id")["is_discount"].transform("mean").between(0.02, 0.98)
    d = d[varies]
    rows = []
    for dept, part in d.groupby("dept_id"):
        if part["id"].nunique() < 3:
            continue
        y = np.log1p(part["sales"].to_numpy())
        X = pd.get_dummies(part[["wday", "month"]].astype(str), drop_first=True).astype(float)
        X["is_discount"] = part["is_discount"].to_numpy()
        X["snap"] = part["snap"].to_numpy()
        X["has_event"] = part["has_event"].to_numpy()
        X["trend"] = part["trend"].to_numpy()   # sales drift over time
        # Subtract each product's own mean (product fixed effects)
        ids = part["id"].to_numpy()
        Xd = X - X.groupby(ids).transform("mean")
        yd = y - pd.Series(y).groupby(ids).transform("mean").to_numpy()
        coef = LinearRegression().fit(Xd, yd).coef_[list(X.columns).index("is_discount")]
        rows.append({
            "dept_id": dept,
            "products_with_discounts": int(part["id"].nunique()),
            "discount_days_share": float(part["is_discount"].mean()),
            "estimated_lift_pct": float(np.expm1(coef) * 100),
        })
    return pd.DataFrame(rows).sort_values("estimated_lift_pct", ascending=False)


# ---------------------------------------------------------------------------
# 6. Explanations and reorder alerts for the app
# ---------------------------------------------------------------------------
FEATURE_LABELS = {
    "item_id": "This product's usual level", "dept_id": "Department", "store_id": "This store",
    "wday": "Day of week", "month": "Month", "day_of_month": "Day of month",
    "is_weekend": "Weekend", "wday_sin": "Day of week (cycle)", "wday_cos": "Day of week (cycle)",
    "snap": "Benefit-payment day (SNAP)", "has_event": "Holiday or event", "event_type_code": "Event type",
    "lag_7": "Sales same day last week", "lag_14": "Sales 2 weeks ago", "lag_28": "Sales 4 weeks ago",
    "rmean_7": "Recent 7-day average", "rmean_28": "Recent 28-day average", "rstd_28": "Recent ups and downs",
    "sell_price": "Price", "price_ratio": "Price vs usual price", "is_discount": "Discount running",
    "price_change_wk": "Price change vs last week",
}


def explain(model, rows: pd.DataFrame, top_n: int = 6) -> pd.DataFrame:
    """Per-forecast reasons. LightGBM's pred_contrib gives SHAP values directly."""
    contrib = model.predict(rows[FEATURES], pred_contrib=True)
    cols = FEATURES + ["base"]
    c = pd.DataFrame(contrib, columns=cols, index=rows["id"].to_numpy())
    # merge the two day-of-week cycle columns into one reason
    c["wday_sin"] = c["wday_sin"] + c["wday_cos"]
    c = c.drop(columns=["wday_cos"])
    long = c.drop(columns=["base"]).rename_axis("id").reset_index().melt(id_vars="id", var_name="feature", value_name="contribution")
    long["abs"] = long["contribution"].abs()
    long = long.sort_values(["id", "abs"], ascending=[True, False]).groupby("id").head(top_n)
    long["reason"] = long["feature"].map(FEATURE_LABELS)
    base = c["base"].rename_axis("id").reset_index()
    return long.drop(columns=["abs"]).merge(base, on="id")


def reorder_alerts(fc: pd.DataFrame) -> pd.DataFrame:
    """Alerts for the planning day (the second day of the test period).

    M5 has no stock data, so stock is simulated: a store that orders by the
    simple rule (same day last week) would have `planned_stock` on the shelf
    tomorrow morning. The model then flags where that plan falls short.
    """
    days = sorted(fc["date"].unique())
    d0, d1 = days[0], days[1]
    a0 = fc[fc["date"] == d0].set_index("id")
    a1 = fc[fc["date"] == d1].set_index("id")
    left_tonight = np.maximum(0, np.round(a0["naive_7"]) - a0["actual"]).reindex(a1.index).fillna(0)
    al = a1[["item_id", "dept_id", "store_id", "date", "p50", "p90", "sell_price"]].copy()
    al["planned_stock"] = np.maximum(left_tonight, np.round(a1["naive_7"]))
    al["extra_order"] = np.maximum(0, np.ceil(al["p90"] - al["planned_stock"]))
    al["risk"] = np.select([al["planned_stock"] < al["p50"], al["planned_stock"] < al["p90"]],
                           ["High", "Medium"], "Safe")
    al["risk_rank"] = al["risk"].map({"High": 0, "Medium": 1, "Safe": 2})
    al = al.reset_index().sort_values(["risk_rank", "extra_order"], ascending=[True, False])
    return al.drop(columns=["risk_rank"])


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def run_all(cfg: Config) -> dict:
    print("1/7 Loading data"); sales, calendar, prices = load_raw(cfg)
    print(f"    {len(sales)} product-store series")
    print("2/7 Reshaping and adding prices")
    long = add_prices(to_long(sales, calendar, cfg), prices)
    print("3/7 Building features"); df = add_features(long)
    train, test = split(df, cfg)
    print(f"    train rows {len(train):,}, test rows {len(test):,}")
    print("4/7 Training quantile models"); models = train_quantile_models(train, cfg)
    print("5/7 Evaluating"); fc = predict(models, test); metrics = evaluate(fc)
    print(json.dumps(metrics, indent=2))
    print("6/7 Inventory simulation and discount lift")
    sim = run_simulations(fc, cfg); lift = discount_lift(train)
    print(sim[["policy_name", "stockout_rate", "fill_rate", "avg_leftover_units", "total_cost"]].to_string(index=False))
    print("7/7 Explanations, alerts and saving files for the app")
    save_artifacts(cfg, df, test, fc, metrics, sim, lift, models)
    return metrics


def save_artifacts(cfg, df, test, fc, metrics, sim, lift, models) -> None:
    """Write the small files the web app reads."""
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    alerts = reorder_alerts(fc)
    plan_day = test[test["date"] == alerts["date"].iloc[0]]
    reasons = explain(models[0.5], plan_day)
    hist_start = fc["date"].min() - pd.Timedelta(days=56)
    history = df[(df["date"] >= hist_start) & (df["date"] < fc["date"].min())][["id", "date", "sales"]]
    importance = pd.DataFrame({"feature": FEATURES, "gain": models[0.5].booster_.feature_importance("gain")})
    importance["reason"] = importance["feature"].map(FEATURE_LABELS)

    fc.to_parquet(out / "forecasts.parquet", index=False)
    history.to_parquet(out / "history.parquet", index=False)
    alerts.to_parquet(out / "alerts.parquet", index=False)
    reasons.to_parquet(out / "reasons.parquet", index=False)
    sim.to_csv(out / "simulation.csv", index=False)
    lift.to_csv(out / "discount_lift.csv", index=False)
    importance.sort_values("gain", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    cfg_dict = asdict(cfg); cfg_dict["quantiles"] = list(cfg.quantiles)
    (out / "metrics.json").write_text(json.dumps({"metrics": metrics, "config": cfg_dict}, indent=2))
    print(f"Done. Files written to {out.resolve()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--out-dir", default="artifacts")
    p.add_argument("--max-items", type=int, default=None)
    a = p.parse_args()
    run_all(Config(data_dir=a.data_dir, out_dir=a.out_dir, max_items=a.max_items))
