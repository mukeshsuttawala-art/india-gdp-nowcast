import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, mean_absolute_error

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def date_to_indian_fy_quarter(dt_series: pd.Series) -> pd.Series:
    p = dt_series.dt.to_period("Q-MAR")
    return p.apply(lambda x: f"{x.start_time.year if x.quarter != 4 else x.start_time.year - 1}Q{x.quarter}")


def build_vintage_features(daily_nse: pd.DataFrame, base_quarterly: pd.DataFrame, max_trading_days: int) -> pd.DataFrame:
    """
    Rebuilds quarterly NSE features using ONLY the first `max_trading_days` of each quarter
    (21 ≈ Month 1, 42 ≈ Month 2, 99 ≈ Full Quarter).
    """
    df_d = daily_nse.copy()
    df_d["fiscal_quarter"] = date_to_indian_fy_quarter(df_d.index.to_series())
    df_d["day_in_q"] = df_d.groupby("fiscal_quarter").cumcount() + 1

    # Truncate each quarter to the simulated vintage day
    trunc = df_d[df_d["day_in_q"] <= max_trading_days]
    nse_agg = trunc.groupby("fiscal_quarter").agg(
        bank_mean=("nifty_bank", "mean"),
        auto_mean=("nifty_auto", "mean"),
        fmcg_mean=("nifty_fmcg", "mean"),
        infra_mean=("nifty_infra", "mean"),
        vix_mean=("india_vix", "mean"),
    ).reset_index()

    # Merge truncated NSE with yield curve & target GVA
    cols_keep = ["fiscal_quarter", "yield_10y", "yield_91d", "gva_yoy", "covid_shock"]
    m = nse_agg.merge(base_quarterly[cols_keep], on="fiscal_quarter", how="inner")
    m = m.sort_values("fiscal_quarter").reset_index(drop=True)

    # Engineer features strictly from vintage-truncated data
    for col in ["bank", "auto", "fmcg", "infra"]:
        m[f"{col}_yoy"] = (m[f"{col}_mean"] / m[f"{col}_mean"].shift(4) - 1.0) * 100.0
        m[f"{col}_qoq"] = (m[f"{col}_mean"] / m[f"{col}_mean"].shift(1) - 1.0) * 100.0

    m["cyclical_vs_defensive_yoy"] = 0.5 * (m["auto_yoy"] + m["infra_yoy"]) - m["fmcg_yoy"]
    m["vix_qoq_chg"] = m["vix_mean"] - m["vix_mean"].shift(1)
    m["spread_10y_91d"] = m["yield_10y"] - m["yield_91d"]
    m["spread_10y_91d_chg"] = m["spread_10y_91d"] - m["spread_10y_91d"].shift(1)
    m["auto_yoy_lag1"] = m["auto_yoy"].shift(1)
    m["bank_yoy_lag1"] = m["bank_yoy"].shift(1)
    m["vix_mean_lag1"] = m["vix_mean"].shift(1)
    m["gva_yoy_lag1"] = m["gva_yoy"].shift(1)
    return m


def evaluate_vintage(df_v: pd.DataFrame, feature_cols: list) -> tuple:
    hist = df_v.dropna(subset=["gva_yoy"] + feature_cols).reset_index(drop=True)
    test_start_idx = hist.index[hist["fiscal_quarter"] >= "2019Q1"][0]

    actuals, preds, covid_flags = [], [], []
    for i in range(test_start_idx, len(hist)):
        train_clean = hist.iloc[:i]
        train_clean = train_clean[train_clean["covid_shock"] == 0]
        test_row = hist.iloc[[i]]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-1, 3, 25)))
        ]).fit(train_clean[feature_cols], train_clean["gva_yoy"].values)

        actuals.append(test_row["gva_yoy"].values[0])
        preds.append(model.predict(test_row[feature_cols])[0])
        covid_flags.append(test_row["covid_shock"].values[0])

    res = pd.DataFrame({"actual": actuals, "pred": preds, "covid": covid_flags})
    ex_cov = res[res["covid"] == 0]
    rmse = np.sqrt(mean_squared_error(ex_cov["actual"], ex_cov["pred"]))
    mae = mean_absolute_error(ex_cov["actual"], ex_cov["pred"])
    return rmse, mae


def main():
    daily_nse = pd.read_csv(RAW_DIR / "nse_market_daily.csv", index_col=0, parse_dates=True)
    base_q = pd.read_csv(PROCESSED_DIR / "checkpoint2_features.csv")

    feature_cols = [
        "gva_yoy_lag1",
        "bank_yoy", "auto_yoy", "fmcg_yoy", "infra_yoy",
        "cyclical_vs_defensive_yoy",
        "bank_qoq", "auto_qoq", "infra_qoq",
        "vix_mean", "vix_qoq_chg",
        "spread_10y_91d", "spread_10y_91d_chg",
        "auto_yoy_lag1", "bank_yoy_lag1", "vix_mean_lag1"
    ]

    vintages = [
        ("Month 1 (Day 30 / ~21 Trading Days)", 21),
        ("Month 2 (Day 60 / ~42 Trading Days)", 42),
        ("Month 3 (Day 90 / Full Quarter)", 99),
    ]

    rows = []
    print("================ CHECKPOINT 4: INTRA-QUARTER VINTAGE PROOF ================")
    for label, days in vintages:
        df_v = build_vintage_features(daily_nse, base_q, days)
        rmse, mae = evaluate_vintage(df_v, feature_cols)
        rows.append({"Vintage": label, "RMSE (% pts)": round(rmse, 3), "MAE (% pts)": round(mae, 3)})

    v_df = pd.DataFrame(rows)
    print(v_df.to_string(index=False))
    v_df.to_csv(RESULTS_DIR / "checkpoint4_vintage_results.csv", index=False)

    # Plot Information Arrival Curve
    plt.figure(figsize=(8, 4.5))
    short_labels = ["Month 1\n(Day 30)", "Month 2\n(Day 60)", "Month 3\n(Day 90)"]
    plt.plot(short_labels, v_df["RMSE (% pts)"], marker="o", linewidth=2.5, markersize=8, color="#1f77b4", label="Out-of-Sample RMSE")
    plt.plot(short_labels, v_df["MAE (% pts)"], marker="s", linewidth=2.5, markersize=8, color="#ff7f0e", label="Out-of-Sample MAE")
    plt.axhline(1.987, color="gray", linestyle="--", label="AR(1) Benchmark RMSE (1.987)")
    plt.ylabel("Forecast Error (% points)")
    plt.title("Information Arrival Curve: Nowcast Accuracy Across the Quarter (Ex-COVID)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "checkpoint4_vintage_rmse.png", dpi=150)
    print(f"\nSaved vintage accuracy chart to {RESULTS_DIR / 'checkpoint4_vintage_rmse.png'}")


if __name__ == "__main__":
    main()
