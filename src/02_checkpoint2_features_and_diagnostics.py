import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("fiscal_quarter").reset_index(drop=True).copy()

    # 1. YoY Sectoral Growth (%) - matches YoY GVA/GDP scale
    for col in ["bank", "auto", "fmcg", "infra"]:
        mean_col = f"{col}_mean"
        df[f"{col}_yoy"] = (df[mean_col] / df[mean_col].shift(4) - 1.0) * 100.0
        df[f"{col}_qoq"] = (df[mean_col] / df[mean_col].shift(1) - 1.0) * 100.0

    # 2. Cross-Sectional Cyclical vs Defensive Rotation (Auto + Infra vs FMCG)
    df["cyclical_vs_defensive_yoy"] = 0.5 * (df["auto_yoy"] + df["infra_yoy"]) - df["fmcg_yoy"]

    # 3. Volatility & Risk Dynamics
    df["vix_qoq_chg"] = df["vix_mean"] - df["vix_mean"].shift(1)
    df["vix_spread"] = df["vix_max"] - df["vix_mean"]

    # 4. Yield Curve Slope & Change (in percentage points)
    df["spread_10y_91d"] = df["yield_10y"] - df["yield_91d"]
    df["spread_10y_1y"] = df["yield_10y"] - df["yield_1y"]
    df["spread_10y_91d_chg"] = df["spread_10y_91d"] - df["spread_10y_91d"].shift(1)

    # 5. Economic Transmission Lags (t-1 quarter)
    df["spread_10y_91d_lag1"] = df["spread_10y_91d"].shift(1)
    df["bank_yoy_lag1"] = df["bank_yoy"].shift(1)
    df["auto_yoy_lag1"] = df["auto_yoy"].shift(1)
    df["vix_mean_lag1"] = df["vix_mean"].shift(1)

    # 6. COVID-19 Shock Indicator (FY21 lockdown & base-effect rebound)
    covid_quarters = {"2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1"}
    df["covid_shock"] = df["fiscal_quarter"].isin(covid_quarters).astype(int)

    return df


def run_diagnostics(df: pd.DataFrame):
    candidate_features = [
        "bank_yoy", "auto_yoy", "fmcg_yoy", "infra_yoy",
        "cyclical_vs_defensive_yoy",
        "bank_qoq", "auto_qoq", "infra_qoq",
        "vix_mean", "vix_qoq_chg",
        "spread_10y_91d", "spread_10y_1y", "spread_10y_91d_chg",
        "spread_10y_91d_lag1", "bank_yoy_lag1", "auto_yoy_lag1", "vix_mean_lag1"
    ]

    # Filter to completed quarters with valid YoY features (2011Q1 - 2026Q2)
    hist = df.dropna(subset=["gva_yoy", "bank_yoy", "spread_10y_91d_lag1"]).copy()
    ex_covid = hist[hist["covid_shock"] == 0].copy()

    print("================ CHECKPOINT 2: STATIONARITY & CORRELATION REPORT ================")
    print(f"Usable Historical Sample: {len(hist)} quarters ({hist['fiscal_quarter'].min()} to {hist['fiscal_quarter'].max()})")
    print(f"Ex-COVID Normal Sample:   {len(ex_covid)} quarters\n")

    rows = []
    for feat in ["gva_yoy"] + candidate_features:
        series = hist[feat].dropna()
        adf_stat, p_val, _, _, _, _ = adfuller(series, autolag="AIC")
        corr_all = hist["gva_yoy"].corr(hist[feat]) if feat != "gva_yoy" else 1.0
        corr_ex_covid = ex_covid["gva_yoy"].corr(ex_covid[feat]) if feat != "gva_yoy" else 1.0
        rows.append({
            "feature": feat,
            "adf_pvalue": round(p_val, 4),
            "stationary_5pct": "YES" if p_val < 0.05 else "BORDERLINE",
            "corr_full_sample": round(corr_all, 3),
            "corr_ex_covid": round(corr_ex_covid, 3),
        })

    diag_df = pd.DataFrame(rows)
    print(diag_df.to_string(index=False))

    # Save Heatmap for Top Features (Ex-COVID)
    top_cols = ["gva_yoy", "bank_yoy", "auto_yoy", "fmcg_yoy", "infra_yoy",
                "spread_10y_91d", "spread_10y_91d_lag1", "vix_mean"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(ex_covid[top_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.8, vmax=0.8)
    plt.title("India Real GVA Growth vs. Market Signals (Ex-COVID, FY12–FY27 Q2)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "checkpoint2_correlation_heatmap.png", dpi=150)
    print(f"\nSaved correlation heatmap to {RESULTS_DIR / 'checkpoint2_correlation_heatmap.png'}")

    # Show current ongoing quarter (2026Q3) feature values
    live_row = df[df["fiscal_quarter"] == df["fiscal_quarter"].max()][["fiscal_quarter"] + candidate_features[:12]]
    print("\nCurrent Ongoing Quarter (2026Q3) Engineered Signals:")
    print(live_row.T.to_string())


if __name__ == "__main__":
    raw_master = pd.read_csv(PROCESSED_DIR / "checkpoint1_master_quarterly.csv")
    feat_df = build_features(raw_master)
    feat_df.to_csv(PROCESSED_DIR / "checkpoint2_features.csv", index=False)
    run_diagnostics(feat_df)
