
import pandas as pd

exemplos = pd.Series([
    "2025-08-18 08:03:56",
    "2025-08-07 06:59:56",
    "2025-07-06 20:56:56",
    "2025-08-05 20:49:56",
])

ts = pd.to_datetime(exemplos, format="mixed", errors="coerce")

ts_unix = ts.apply(
    lambda x: x.timestamp() if pd.notna(x) else float("nan")
)

print(pd.DataFrame({
    "original": exemplos,
    "convertido": ts,
    "unix": ts_unix,
    "volta_para_data": pd.to_datetime(ts_unix, unit="s"),
}))