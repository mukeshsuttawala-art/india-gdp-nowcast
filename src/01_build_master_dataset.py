import re
import openpyxl
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def parse_rbi_gdp_workbook(filepath: Path) -> pd.DataFrame:
    """
    Parses multi-sheet RBI DBIE Quarterly GVA/GDP Excel export (NAS:2011-12 & NAS:2022-23),
    computes YoY % growth within each base-year regime independently, and splices cleanly.
    """
    wb = openpyxl.load_workbook(filepath, data_only=True)
    regime_frames = []

    for sheet in wb.sheetnames:
        ws = wb[sheet]
        rows = []
        current_fy = None
        for r in range(1, ws.max_row + 1):
            vals = [ws.cell(r, c).value for c in range(1, ws.max_column + 1)]
            non_null = [v for v in vals if v is not None]
            if not non_null:
                continue

            # Detect Fiscal Year string like '2011-12' or '2026-27'
            for v in non_null[:3]:
                if isinstance(v, str) and re.match(r"^\d{4}-\d{2}$", v.strip()):
                    current_fy = v.strip()

            # Detect Quarter row ('Q1', 'Q2', 'Q3', 'Q4')
            q_match = [v.strip() for v in non_null[:4] if isinstance(v, str) and v.strip() in {"Q1", "Q2", "Q3", "Q4"}]
            num_vals = [float(v) for v in non_null if isinstance(v, (int, float))]

            if current_fy and q_match and len(num_vals) >= 1:
                quarter = q_match[0]
                # Rightmost numeric column is Total GVA / Total GDP at Constant Prices
                total_real = num_vals[-1]
                start_yr = int(current_fy.split("-")[0])
                fiscal_q = f"{start_yr}{quarter}"
                rows.append({
                    "regime": sheet,
                    "fiscal_quarter": fiscal_q,
                    "real_level": total_real
                })

        if not rows:
            continue

        df_reg = pd.DataFrame(rows).drop_duplicates(subset=["fiscal_quarter"]).sort_values("fiscal_quarter")
        # Compute YoY % growth strictly inside each base-year regime
        df_reg["gva_yoy"] = (df_reg["real_level"] / df_reg["real_level"].shift(4) - 1.0) * 100.0
        regime_frames.append(df_reg)

    combined = pd.concat(regime_frames, ignore_index=True)
    # Prefer newer base-year regime (e.g., NAS:2022-23) where overlapping quarters exist
    combined = combined.sort_values(["fiscal_quarter", "regime"]).drop_duplicates(subset=["fiscal_quarter"], keep="last")
    combined = combined.dropna(subset=["gva_yoy"]).sort_values("fiscal_quarter").reset_index(drop=True)
    return combined[["fiscal_quarter", "regime", "gva_yoy"]]


def parse_rbi_10y_gsec(filepath: Path) -> pd.DataFrame:
    """Parses monthly 10Y and 1Y SGL G-Sec yields from RBI DBIE export."""
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb.active
    records = []
    for r in range(8, ws.max_row + 1):
        ym = ws.cell(r, 2).value
        if not isinstance(ym, str) or not re.match(r"^[A-Za-z]{3}-\d{4}$", ym.strip()):
            continue
        dt = pd.to_datetime(ym.strip(), format="%b-%Y") + pd.offsets.MonthEnd(0)
        y1 = ws.cell(r, 3).value    # Column C = 1 Year
        y10 = ws.cell(r, 12).value  # Column L = 10 Years
        records.append({
            "date": dt,
            "yield_1y": float(y1) if isinstance(y1, (int, float)) else np.nan,
            "yield_10y": float(y10) if isinstance(y10, (int, float)) else np.nan,
        })
    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return df


def parse_rbi_91d_tbill(filepath: Path) -> pd.DataFrame:
    """Parses weekly 91-Day T-Bill auction cut-off yields from RBI DBIE export."""
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb.active
    records = []
    for r in range(10, ws.max_row + 1):
        auc_dt = ws.cell(r, 2).value
        # Column 14 is 'Implicit Yield at Cut-off Price (percent)'
        yld = ws.cell(r, 14).value
        if auc_dt is not None and isinstance(yld, (int, float)):
            records.append({
                "date": pd.to_datetime(auc_dt),
                "yield_91d": float(yld)
            })
    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return df


def date_to_indian_fy_quarter(dt_series: pd.Series) -> pd.Series:
    """Maps calendar dates to Indian Fiscal Quarters ('2011Q1' = Apr-Jun 2011)."""
    p = dt_series.dt.to_period("Q-MAR")
    return p.apply(lambda x: f"{x.start_time.year if x.quarter != 4 else x.start_time.year - 1}Q{x.quarter}")


def fetch_nse_daily() -> pd.DataFrame:
    tickers = {
        "^NSEBANK": "nifty_bank",
        "^CNXAUTO": "nifty_auto",
        "^CNXFMCG": "nifty_fmcg",
        "^CNXINFRA": "nifty_infra",
        "^INDIAVIX": "india_vix",
    }
    print("Downloading daily NSE sectoral indices and India VIX (2010-04-01 to present)...")
    raw = yf.download(list(tickers.keys()), start="2010-04-01", progress=False, auto_adjust=True)["Close"]
    raw = raw.rename(columns=tickers).sort_index().ffill(limit=3)
    raw.index = pd.to_datetime(raw.index)
    raw.to_csv(RAW_DIR / "nse_market_daily.csv")
    return raw


def main():
    print("1. Parsing RBI Quarterly Real GVA/GDP...")
    df_gdp = parse_rbi_gdp_workbook(RAW_DIR / "rbi_gdp_quarterly.xlsx")
    df_gdp.to_csv(PROCESSED_DIR / "clean_gdp_yoy.csv", index=False)

    print("2. Parsing RBI 10Y G-Sec & 91-Day T-Bill Yields...")
    df_10y = parse_rbi_10y_gsec(RAW_DIR / "rbi_10y_gsec.xlsx")
    df_91d = parse_rbi_91d_tbill(RAW_DIR / "rbi_91d_tbill.xlsx")
    df_10y.to_csv(PROCESSED_DIR / "clean_10y_gsec_monthly.csv", index=False)
    df_91d.to_csv(PROCESSED_DIR / "clean_91d_tbill_weekly.csv", index=False)

    print("3. Fetching NSE Sectoral Indices & India VIX...")
    df_nse = fetch_nse_daily()

    # Aggregate daily NSE to Indian Fiscal Quarters
    nse_q = df_nse.copy()
    nse_q["fiscal_quarter"] = date_to_indian_fy_quarter(nse_q.index.to_series())
    nse_agg = nse_q.groupby("fiscal_quarter").agg(
        trading_days=("nifty_bank", "count"),
        bank_mean=("nifty_bank", "mean"),
        auto_mean=("nifty_auto", "mean"),
        fmcg_mean=("nifty_fmcg", "mean"),
        infra_mean=("nifty_infra", "mean"),
        vix_mean=("india_vix", "mean"),
        vix_max=("india_vix", "max"),
    ).reset_index()

    # Aggregate 10Y G-Sec and 91D T-Bill to Indian Fiscal Quarters
    df_10y["fiscal_quarter"] = date_to_indian_fy_quarter(df_10y["date"])
    gsec_agg = df_10y.groupby("fiscal_quarter")[["yield_10y", "yield_1y"]].mean().reset_index()

    df_91d["fiscal_quarter"] = date_to_indian_fy_quarter(df_91d["date"])
    tbill_agg = df_91d.groupby("fiscal_quarter")[["yield_91d"]].mean().reset_index()

    # Merge everything on fiscal_quarter (left join from nse_agg so ongoing quarter Q3 FY27 is preserved!)
    master = (
        nse_agg
        .merge(gsec_agg, on="fiscal_quarter", how="left")
        .merge(tbill_agg, on="fiscal_quarter", how="left")
        .merge(df_gdp, on="fiscal_quarter", how="left")
    )
    master = master[master["fiscal_quarter"] >= "2010Q1"].reset_index(drop=True)
    master.to_csv(PROCESSED_DIR / "checkpoint1_master_quarterly.csv", index=False)

    print("\n================ CHECKPOINT 1 VERIFICATION REPORT ================")
    print(f"Master Quarterly Table Shape: {master.shape}")
    print(f"Quarters Range: {master['fiscal_quarter'].min()} to {master['fiscal_quarter'].max()}")
    print(f"Completed GVA/GDP YoY Quarters: {master['gva_yoy'].notna().sum()} (through {master.dropna(subset=['gva_yoy'])['fiscal_quarter'].max()})")
    print("\nMissing values per column (only ongoing quarter 2026Q3 should have NaN for gva_yoy):")
    print(master.isna().sum())
    print("\nLast 6 Quarters Preview:")
    print(master.tail(6).to_string(index=False))


if __name__ == "__main__":
    main()
