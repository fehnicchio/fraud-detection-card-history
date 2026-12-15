
import pandas as pd
from pathlib import Path

base = Path("data/processed/unified")

for nome in ["train_unified.csv", "val_unified.csv", "test_unified.csv"]:
    caminho = base / nome
    df = pd.read_csv(caminho)

    print(f"\n{'=' * 60}")
    print(f"{nome}: {len(df):,} registros")
    print(f"Período Unix: {df['timestamp'].min():.0f} até {df['timestamp'].max():.0f}")
    print(f"Taxa de fraude: {df['is_fraud'].mean():.2%}")

    print("\nPor canal:")
    print(
        df.groupby("channel")
        .agg(
            registros=("is_fraud", "size"),
            fraudes=("is_fraud", "sum"),
            taxa_fraude=("is_fraud", "mean"),
            inicio=("timestamp", "min"),
            fim=("timestamp", "max"),
        )
        .to_string()
    )

    print("\nPor fonte:")
    print(
        df.groupby("source")
        .agg(
            registros=("is_fraud", "size"),
            fraudes=("is_fraud", "sum"),
            taxa_fraude=("is_fraud", "mean"),
            inicio=("timestamp", "min"),
            fim=("timestamp", "max"),
        )
        .to_string()
    )