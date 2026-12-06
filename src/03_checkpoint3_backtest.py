import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV, ElasticNetCV
from sklearn.metrics import mean_squared_error, mean_absolute_error

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MARKET_FEATURES = [
    "bank_yoy", "auto_yoy", "fmcg_yoy", "infra_yoy",
    "cyclical_vs_defensive_yoy",
    "bank_qoq", "auto_qoq", "infra_qoq",
    "vix_mean", "vix_qoq_chg",
    "spread_10y_91d", "spread_10y_91d_chg",
    "auto_yoy_lag1", "bank_yoy_lag1", "vix_mean_lag1"
]


def directional_accuracy(y_true, y_pred, y_prev):
    actual_dir = np.sign(y_true - y_prev)
    pred_dir = np.sign(y_pred - y_prev)
    return np.mean(actual_dir == pred_dir) * 100.0


def main():
    df = pd.read_csv(PROCESSED_DIR / "checkpoint2_features.csv")
    df = df.sort_values("fiscal_quarter").reset_index(drop=True)
    df["gva_yoy_lag1"] = df["gva_yoy"].shift(1)

    # Separate completed historical quarters vs. ongoing live quarter (2026Q3)
    live_df = df[df["gva_yoy"].isna()].tail(1).copy()
    hist = df.dropna(subset=["gva_yoy", "gva_yoy_lag1"] + MARKET_FEATURES).reset_index(drop=True)

    # Expanding-window walk-forward validation starting at 2019Q1
    test_start_idx = hist.index[hist["fiscal_quarter"] >= "2019Q1"][0]

    records = []
    for i in range(test_start_idx, len(hist)):
        test_row = hist.iloc[[i]]
        # Exclude COVID shock quarters from training folds so linear weights stay clean
        train_df = hist.iloc[:i]
        train_clean = train_df[train_df["covid_shock"] == 0]

        y_train = train_clean["gva_yoy"].values
        y_actual = test_row["gva_yoy"].values[0]
        y_prev = test_row["gva_yoy_lag1"].values[0]

        # 1. Benchmark: AR(1)
        m_ar1 = LinearRegression().fit(train_clean[["gva_yoy_lag1"]], y_train)
        pred_ar1 = m_ar1.predict(test_row[["gva_yoy_lag1"]])[0]

        # 2. Market-Only Ridge
        m_mkt = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-1, 3, 25)))
        ]).fit(train_clean[MARKET_FEATURES], y_train)
        pred_mkt = m_mkt.predict(test_row[MARKET_FEATURES])[0]

        # 3. AR(1) + Market Ridge
        combo_cols = ["gva_yoy_lag1"] + MARKET_FEATURES
        m_combo_ridge = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-1, 3, 25)))
        ]).fit(train_clean[combo_cols], y_train)
        pred_combo_ridge = m_combo_ridge.predict(test_row[combo_cols])[0]

        # 4. AR(1) + Market ElasticNet
        m_combo_enet = Pipeline([
            ("scaler", StandardScaler()),
            ("enet", ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], cv=5, max_iter=5000))
        ]).fit(train_clean[combo_cols], y_train)
        pred_combo_enet = m_combo_enet.predict(test_row[combo_cols])[0]

        records.append({
            "fiscal_quarter": test_row["fiscal_quarter"].values[0],
            "covid_shock": test_row["covid_shock"].values[0],
            "actual_gva": y_actual,
            "prev_gva": y_prev,
            "pred_ar1": pred_ar1,
            "pred_mkt_ridge": pred_mkt,
            "pred_ar1_mkt_ridge": pred_combo_ridge,
            "pred_ar1_mkt_enet": pred_combo_enet,
        })

    res_df = pd.DataFrame(records)
    res_df.to_csv(RESULTS_DIR / "checkpoint3_backtest_predictions.csv", index=False)

    # Evaluate on Ex-COVID out-of-sample quarters (clean economic regime)
    eval_df = res_df[res_df["covid_shock"] == 0].copy()

    print("================ CHECKPOINT 3: WALK-FORWARD BACKTEST (EX-COVID) ================")
    print(f"Out-of-Sample Test Quarters Evaluated: {len(eval_df)} ({eval_df['fiscal_quarter'].min()} to {eval_df['fiscal_quarter'].max()})\n")

    models_map = {
        "AR(1) Benchmark": "pred_ar1",
        "Market-Only Ridge": "pred_mkt_ridge",
        "AR(1) + Market Ridge": "pred_ar1_mkt_ridge",
        "AR(1) + Market ElasticNet": "pred_ar1_mkt_enet",
    }

    summary_rows = []
    for name, col in models_map.items():
        rmse = np.sqrt(mean_squared_error(eval_df["actual_gva"], eval_df[col]))
        mae = mean_absolute_error(eval_df["actual_gva"], eval_df[col])
        dir_acc = directional_accuracy(eval_df["actual_gva"], eval_df[col], eval_df["prev_gva"])
        summary_rows.append({
            "Model": name,
            "RMSE (% pts)": round(rmse, 3),
            "MAE (% pts)": round(mae, 3),
            "Directional Acc (%)": round(dir_acc, 1),
        })

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    # Fit final production model (AR(1) + Market Ridge) on ALL completed ex-COVID quarters
    final_train = hist[hist["covid_shock"] == 0]
    combo_cols = ["gva_yoy_lag1"] + MARKET_FEATURES
    final_model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-1, 3, 25)))
    ]).fit(final_train[combo_cols], final_train["gva_yoy"].values)

    joblib.dump({"model": final_model, "features": combo_cols}, MODELS_DIR / "best_nowcast_model.joblib")

    # Predict Live Ongoing Quarter (2026Q3)
    if not live_df.empty:
        live_pred = final_model.predict(live_df[combo_cols])[0]
        # 90% empirical prediction interval (+/- 1.645 * out-of-sample RMSE)
        oos_rmse = np.sqrt(mean_squared_error(eval_df["actual_gva"], eval_df["pred_ar1_mkt_ridge"]))
        ci_low, ci_high = live_pred - 1.645 * oos_rmse, live_pred + 1.645 * oos_rmse
        print(f"\n================ LIVE NOWCAST: {live_df['fiscal_quarter'].values[0]} (FY27 Q3) ================")
        print(f"Previous Quarter Actual GVA (2026Q2): {live_df['gva_yoy_lag1'].values[0]:.2f}%")
        print(f"Live Market Nowcast (2026Q3):         {live_pred:.2f}%  (90% CI: {ci_low:.2f}% to {ci_high:.2f}%)")

    # Plot Actual vs Predicted (Ex-COVID)
    plt.figure(figsize=(11, 5))
    plt.plot(eval_df["fiscal_quarter"], eval_df["actual_gva"], marker="o", linewidth=2.5, label="Actual Real GVA (MoSPI/RBI)", color="black")
    plt.plot(eval_df["fiscal_quarter"], eval_df["pred_ar1"], linestyle="--", marker="x", label="AR(1) Benchmark", color="gray", alpha=0.8)
    plt.plot(eval_df["fiscal_quarter"], eval_df["pred_ar1_mkt_ridge"], marker="s", linewidth=2, label="AR(1) + Market Ridge Nowcast", color="#1f77b4")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Real GVA Growth (YoY %)")
    plt.title("India Real GVA Walk-Forward Backtest: Actual vs. Market Nowcast (Ex-COVID)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "checkpoint3_backtest_plot.png", dpi=150)
    print(f"\nSaved backtest plot to {RESULTS_DIR / 'checkpoint3_backtest_plot.png'}")


if __name__ == "__main__":
    main()
