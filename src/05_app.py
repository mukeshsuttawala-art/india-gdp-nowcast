import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import yfinance as yf
from pathlib import Path

st.set_page_config(page_title="India GDP/GVA Market Nowcast", layout="wide")

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")


@st.cache_data
def load_data():
    feat_df = pd.read_csv(PROCESSED_DIR / "checkpoint2_features.csv")
    feat_df = feat_df.sort_values("fiscal_quarter").reset_index(drop=True)
    feat_df["gva_yoy_lag1"] = feat_df["gva_yoy"].shift(1)
    bt_df = pd.read_csv(RESULTS_DIR / "checkpoint3_backtest_predictions.csv")
    vint_df = pd.read_csv(RESULTS_DIR / "checkpoint4_vintage_results.csv")
    return feat_df, bt_df, vint_df


def load_model():
    bundle = joblib.load(MODELS_DIR / "best_nowcast_model.joblib")
    return bundle["model"], bundle["features"]


def compute_feature_contributions(model, features, row_df):
    """Computes exact linear contribution of each standardized feature to the Ridge nowcast."""
    scaler = model.named_steps["scaler"]
    ridge = model.named_steps["ridge"]
    x_scaled = scaler.transform(row_df[features])[0]
    contribs = x_scaled * ridge.coef_
    return pd.DataFrame({
        "Feature": features,
        "Contribution (% pts)": contribs
    }).sort_values("Contribution (% pts)", ascending=True)


def main():
    st.title("India Real GVA Market-Based Nowcast")
    st.caption("High-frequency macroeconomic nowcasting combining NSE Sectoral Indices, India VIX, and RBI Sovereign Yield Curve (Base: 2022–23 Spliced)")

    feat_df, bt_df, vint_df = load_data()
    model, features = load_model()

    live_row = feat_df[feat_df["gva_yoy"].isna()].tail(1)
    q_label = live_row["fiscal_quarter"].values[0]
    prev_gva = live_row["gva_yoy_lag1"].values[0]
    live_pred = model.predict(live_row[features])[0]

    # Use Month 2 optimal vintage RMSE (1.347) for current ~43 trading days
    m2_rmse = vint_df.loc[1, "RMSE (% pts)"]
    ci_low, ci_high = live_pred - 1.645 * m2_rmse, live_pred + 1.645 * m2_rmse

    # Top KPI Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"Live Nowcast ({q_label})", f"{live_pred:.2f}%", f"{live_pred - prev_gva:+.2f}% vs prev Q")
    col2.metric("Previous Actual (2026Q2)", f"{prev_gva:.2f}%")
    col3.metric("90% Confidence Band", f"{ci_low:.2f}% – {ci_high:.2f}%")
    col4.metric("Optimal Vintage RMSE (M2)", f"{m2_rmse:.3f}% pts", "-32.2% vs AR(1)")

    st.divider()

    tab1, tab2, tab3 = st.tabs(["Signal Attribution", "Walk-Forward Backtest", "Intra-Quarter Vintage Proof"])

    with tab1:
        st.subheader(f"What Is Driving the {q_label} Nowcast?")
        contrib_df = compute_feature_contributions(model, features, live_row)

        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["#d62728" if v < 0 else "#2ca02c" for v in contrib_df["Contribution (% pts)"]]
        ax.barh(contrib_df["Feature"], contrib_df["Contribution (% pts)"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Contribution to GVA Nowcast (% points from historical mean)")
        ax.set_title(f"Ridge Model Feature Attribution — {q_label}")
        ax.grid(axis="x", alpha=0.3)
        st.pyplot(fig)

    with tab2:
        st.subheader("Out-of-Sample Walk-Forward Backtest (2019Q1–2026Q2, Ex-COVID)")
        eval_df = bt_df[bt_df["covid_shock"] == 0]
        fig2, ax2 = plt.subplots(figsize=(10, 4.5))
        ax2.plot(eval_df["fiscal_quarter"], eval_df["actual_gva"], marker="o", linewidth=2.5, color="black", label="Actual Real GVA")
        ax2.plot(eval_df["fiscal_quarter"], eval_df["pred_ar1"], linestyle="--", color="gray", label="AR(1) Benchmark")
        ax2.plot(eval_df["fiscal_quarter"], eval_df["pred_ar1_mkt_ridge"], marker="s", linewidth=2, color="#1f77b4", label="AR(1) + Market Ridge")
        ax2.set_ylabel("Real GVA Growth (YoY %)")
        ax2.tick_params(axis="x", rotation=45)
        ax2.legend()
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

        st.dataframe(eval_df[["fiscal_quarter", "actual_gva", "pred_ar1", "pred_ar1_mkt_ridge"]].round(2), use_container_width=True)

    with tab3:
        st.subheader("Information Arrival Curve: Accuracy Across the Quarter")
        st.table(vint_df)
        st.info("Month 2 (~Day 60) delivers the lowest out-of-sample error (1.347% pts RMSE, 1.098% pts MAE). By Month 3, equities begin pricing next quarter's earnings, adding forward-looking noise.")


if __name__ == "__main__":
    main()
