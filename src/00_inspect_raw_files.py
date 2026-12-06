import pandas as pd

files = [
    "data/raw/rbi_gdp_quarterly.xlsx",
    "data/raw/rbi_91d_tbill.xlsx",
]

for f in files:
    xls = pd.ExcelFile(f)
    print(f"\n==================== {f} ====================")
    print("Sheets:", xls.sheet_names)
    for sheet in xls.sheet_names:
        df = pd.read_excel(f, sheet_name=sheet)
        print(f"\n--- Sheet: {sheet} | Shape: {df.shape} ---")
        print(df.dropna(how="all").head(12).to_string())
