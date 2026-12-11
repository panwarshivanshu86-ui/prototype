"""DemandIQ web app (Streamlit).

Reads the files that src/pipeline.py writes into artifacts/ and shows:
overview, forecast with reasons, reorder alerts, and discount lift.

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ART = Path(__file__).parent / "artifacts"

st.set_page_config(page_title="DemandIQ", page_icon="📦", layout="wide")


@st.cache_data
def load():
    meta = json.loads((ART / "metrics.json").read_text())
    return {
        "metrics": meta["metrics"],
        "config": meta["config"],
        "fc": pd.read_parquet(ART / "forecasts.parquet"),
        "hist": pd.read_parquet(ART / "history.parquet"),
        "alerts": pd.read_parquet(ART / "alerts.parquet"),
        "reasons": pd.read_parquet(ART / "reasons.parquet"),
        "sim": pd.read_csv(ART / "simulation.csv"),
        "lift": pd.read_csv(ART / "discount_lift.csv"),
        "imp": pd.read_csv(ART / "feature_importance.csv"),
    }


if not (ART / "metrics.json").exists():
    st.error("No results found. Run `python src/pipeline.py` first, then add the artifacts folder.")
    st.stop()

D = load()
m = D["metrics"]

st.title("DemandIQ")
st.caption(
    f"Promotion-aware demand forecasting for grocery stores · Walmart M5 data, "
    f"{m['n_series']:,} product-store series · backtest {m['test_start']} to {m['test_end']}"
)

tab_over, tab_fc, tab_alert, tab_lift = st.tabs(
    ["Overview", "Forecast and reasons", "Reorder alerts", "Discount lift"])

# ---------------------------------------------------------------- Overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model error (WMAPE, P50)", f"{m['wmape_model_p50']:.1%}")
    c2.metric("Simple rule error (same day last week)", f"{m['wmape_seasonal_naive']:.1%}")
    gain = 1 - m["wmape_model_p50"] / m["wmape_seasonal_naive"]
    c3.metric("Error reduction vs simple rule", f"{gain:.0%}")
    c4.metric("Actuals inside P10–P90 range", f"{m.get('coverage_p10_p90', float('nan')):.0%}",
              help="About 80% is ideal for a P10 to P90 range.")

    st.subheader("What each ordering rule would have done to the shelves")
    st.write("The backtest period replayed through a simulated store: each evening it orders up to "
             "the next day's target, and customers can only buy what is on the shelf.")
    sim = D["sim"].copy()
    show = pd.DataFrame({
        "Ordering rule": sim["policy_name"],
        "Days with empty shelf": sim["stockout_rate"].map("{:.1%}".format),
        "Demand served (fill rate)": sim["fill_rate"].map("{:.1%}".format),
        "Avg leftover units": sim["avg_leftover_units"].round(1),
        "Total cost ($)": sim["total_cost"].round(0).astype(int),
    })
    st.dataframe(show, hide_index=True, width="stretch")
    best = sim.loc[sim["total_cost"].idxmin()]
    st.info(f"Cheapest rule: **{best['policy_name']}**. Costs assume lost profit = "
            f"{D['config']['margin_pct']:.0%} of price per unit not sold, and holding = "
            f"{D['config']['holding_pct_per_day']:.0%} of price per unit per day.")

    model_rows = sim[sim["policy"] != "naive_7"].copy()
    model_rows["level"] = model_rows["policy"].str.upper()
    chart = alt.Chart(model_rows).mark_line(point=True).encode(
        x=alt.X("level:N", title="Safety level the store orders to", sort=None),
        y=alt.Y("total_cost:Q", title="Total cost ($)"),
        tooltip=["level", alt.Tooltip("total_cost:Q", format=",.0f"),
                 alt.Tooltip("stockout_rate:Q", format=".1%")],
    ).properties(height=260, title="Total cost by safety level")
    st.altair_chart(chart, width="stretch")

    st.subheader("What the model relies on most")
    imp = D["imp"].groupby("reason", as_index=False)["gain"].sum().sort_values("gain", ascending=False).head(10)
    st.altair_chart(alt.Chart(imp).mark_bar().encode(
        x=alt.X("gain:Q", title="Importance (gain)"),
        y=alt.Y("reason:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260))).properties(height=280), width="stretch")

# ---------------------------------------------------------------- Forecast
with tab_fc:
    fc = D["fc"]
    cs, ci = st.columns(2)
    store = cs.selectbox("Store", sorted(fc["store_id"].unique()))
    # Best sellers first, so the first product shown has a clear pattern
    items = (fc[fc["store_id"] == store].groupby("item_id")["actual"].sum()
             .sort_values(ascending=False).index.tolist())
    item = ci.selectbox("Product (best sellers first)", items)
    sid = f"{item}_{store}_evaluation"
    f = fc[(fc["store_id"] == store) & (fc["item_id"] == item)].sort_values("date")
    sid = f["id"].iloc[0] if len(f) else sid
    h = D["hist"][D["hist"]["id"] == sid].rename(columns={"sales": "actual"})

    past = pd.concat([h[["date", "actual"]], f[["date", "actual"]]])
    band = alt.Chart(f).mark_area(opacity=0.25).encode(
        x=alt.X("date:T", title=None), y=alt.Y("p10:Q", title="Units per day"), y2="p90:Q")
    p50 = alt.Chart(f).mark_line(strokeDash=[5, 3]).encode(x="date:T", y="p50:Q")
    act = alt.Chart(past).mark_line(color="#444").encode(x="date:T", y="actual:Q")
    st.altair_chart((band + p50 + act).properties(height=320), width="stretch")
    st.caption("Solid line: actual sales. Dashed line: P50 forecast. Shaded band: P10 to P90 range. "
               "Each forecast was made 7 days ahead.")
    c1, c2 = st.columns(2)
    c1.metric("Model error for this product (WMAPE)",
              f"{(f['actual'] - f['p50']).abs().sum() / max(f['actual'].sum(), 1e-9):.1%}")
    c2.metric("Discount days in the backtest", int(f["is_discount"].sum()))

    st.subheader("Why the model predicted this")
    r = D["reasons"][D["reasons"]["id"] == sid].copy()
    if len(r):
        day = D["alerts"]["date"].iloc[0]
        r = r.groupby("reason", as_index=False)["contribution"].sum()
        r["direction"] = r["contribution"].map(lambda v: "raises" if v > 0 else "lowers")
        st.write(f"Forecast for {pd.Timestamp(day).date()}: starts from an average of "
                 f"{D['reasons'].loc[D['reasons']['id'] == sid, 'base'].iloc[0]:.1f} units, then:")
        st.altair_chart(alt.Chart(r).mark_bar().encode(
            x=alt.X("contribution:Q", title="Units added or removed"),
            y=alt.Y("reason:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises", "lowers"],
                            range=["#2a9d8f", "#e76f51"]), legend=None),
            tooltip=["reason", alt.Tooltip("contribution:Q", format="+.1f")]).properties(height=220),
            width="stretch")

# ---------------------------------------------------------------- Alerts
with tab_alert:
    al = D["alerts"].copy()
    st.write(f"Planning day: **{pd.Timestamp(al['date'].iloc[0]).date()}**. "
             "Planned stock is what the shelf would hold if the store ordered by the simple rule "
             "(same day last week). It is simulated, because M5 has no stock data. "
             "High risk = planned stock is below likely demand (P50). "
             "Medium = below the high case (P90).")
    store_f = st.multiselect("Stores", sorted(al["store_id"].unique()), default=sorted(al["store_id"].unique()))
    risk_f = st.multiselect("Risk", ["High", "Medium", "Safe"], default=["High", "Medium"])
    al = al[al["store_id"].isin(store_f) & al["risk"].isin(risk_f)]
    k1, k2, k3 = st.columns(3)
    k1.metric("High risk", int((al["risk"] == "High").sum()))
    k2.metric("Medium risk", int((al["risk"] == "Medium").sum()))
    k3.metric("Extra units to order", f"{int(al['extra_order'].sum()):,}")
    st.dataframe(pd.DataFrame({
        "Risk": al["risk"], "Store": al["store_id"], "Product": al["item_id"],
        "Planned stock": al["planned_stock"].astype(int), "Likely demand (P50)": al["p50"].round(0).astype(int),
        "High case (P90)": al["p90"].round(0).astype(int), "Extra to order": al["extra_order"].astype(int),
    }), hide_index=True, width="stretch", height=480)

# ---------------------------------------------------------------- Lift
with tab_lift:
    st.write("How much a discount (price at least 5% below usual) lifts sales, per department. "
             "Each product is compared with itself, controlling for weekday, month, "
             "benefit-payment days and events. This is a first estimate; the full version uses Double ML.")
    lift = D["lift"]
    if len(lift):
        st.altair_chart(alt.Chart(lift).mark_bar().encode(
            x=alt.X("estimated_lift_pct:Q", title="Estimated sales lift from a discount (%)"),
            y=alt.Y("dept_id:N", sort="-x", title=None),
            tooltip=["dept_id", alt.Tooltip("estimated_lift_pct:Q", format=".1f"),
                     "products_with_discounts"]).properties(height=200), width="stretch")
        st.dataframe(lift.round(3), hide_index=True, width="stretch")
        if (lift["estimated_lift_pct"] < 0).all():
            st.warning(
                "The estimate is negative: in M5, weeks with a lower recorded price sold less, not more. "
                "Checked against the 4 weeks before each price cut, cut weeks sold about half as much, "
                "and price-increase weeks sold about 1.5 times as much. That is the opposite of a real "
                "discount effect, so M5 prices are not a clean promotion signal (they may reflect "
                "clearance or stock problems). A dataset with real promotion flags is needed for the "
                "causal layer.")
    else:
        st.write("Not enough products with price changes to estimate a lift.")
