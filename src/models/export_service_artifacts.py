"""
export_service_artifacts.py — Gera os artefatos que o microsserviço precisa (Run 3).

Coloque este arquivo em src/models/ (junto de tft_model_v3.py, tft_losses.py e
tft_features.py) e rode a partir da RAIZ do projeto:

    python src/models/export_service_artifacts.py
    python src/models/export_service_artifacts.py --ckpt "tft-v3-epoch=15-val_loss=0.001172.ckpt"

O que faz:
  1. Valida que tft_features.py reproduz, a partir de amount/hour/day_of_week/channel,
     as mesmas colunas que o treino usou (amount_log, amount_zscore, amount_bin, hour_*, dow_*,
     is_weekend). Se a diferença passar de 1e-6, para.
  2. Usa a média/desvio do valor por canal gravados pelo treino (results/run3/feature_stats.json,
     ajustados só no treino). Para checkpoints antigos, treinados quando o z-score usava
     treino+val+teste, passe --legacy-stats (e use os CSVs daquela época).
  3. Confere que o checkpoint é compatível com o dataset (mesmas variáveis).
  4. Salva os parâmetros do TimeSeriesDataSet (scalers, encoders, lista de features).
  5. Copia o checkpoint e grava o threshold e a configuração do serviço.

Saídas em results/run3/service/:
    tft_v3.ckpt            cópia do checkpoint do Run 3
    dataset_params.pkl     parâmetros do TimeSeriesDataSet de treino
    feature_stats.json     média/desvio do valor por canal
    service_config.json    threshold, janela de histórico, features e métricas de referência
"""

import argparse
import json
import pickle
import shutil
import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from tft_features import FEATURE_COLUMNS, compute_features, fit_amount_stats, save_stats

TOLERANCE = 1e-6


def validate_features(all_df: pd.DataFrame, stats: dict, tol: float = TOLERANCE) -> None:
    """Compara as features recalculadas com as colunas gravadas nos CSVs."""
    recomputed = compute_features(all_df, stats)

    print("\n  Reprodução das features (recalculadas vs colunas dos CSVs):")
    worst = 0.0
    for col in FEATURE_COLUMNS:
        diff = float(np.abs(recomputed[col].to_numpy() - all_df[col].astype(float).to_numpy()).max())
        worst = max(worst, diff)
        status = "OK" if diff <= tol else "DIFERENTE"
        print(f"    {col:<14} max|diff| = {diff:.3e}   {status}")

    if worst > tol:
        raise SystemExit(
            f"\n❌ As features recalculadas não batem com as dos CSVs (pior diferença {worst:.3e}).\n"
            "   O serviço produziria entradas diferentes das do treino. Não prossiga."
        )
    print("  ✅ Reprodução exata.")


def main():
    parser = argparse.ArgumentParser(description="Exporta artefatos do TFT Run 3 para o microsserviço")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Nome do .ckpt em results/tft_checkpoints_v3 "
                             "(default: o registrado em results/run3/tft_v3_metrics.json)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Threshold a gravar (default: max-F1 do val registrado no JSON de métricas)")
    parser.add_argument("--legacy-stats", action="store_true",
                        help="recalcula média/desvio com treino+val+teste, como antes desta revisão "
                             "(só para checkpoints antigos)")
    args = parser.parse_args()

    # Imports pesados aqui dentro, para validate_features poder ser testada sem torch.
    from tft_losses import WeightedBCELoss  # noqa: F401  (registra a classe da loss para o load)
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from tft_features import load_stats
    from tft_model_v3 import CKPT_PATH, KNOWN_REALS, RESULTS_PATH, load_splits, make_dataset

    out_dir = RESULTS_PATH / "service"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Checkpoint e threshold ──────────────────────────────────────────────
    metrics_path = RESULTS_PATH / "tft_v3_metrics.json"
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    ckpt_name = args.ckpt or metrics.get("checkpoint")
    if not ckpt_name:
        raise SystemExit("Informe o checkpoint com --ckpt (não achei results/run3/tft_v3_metrics.json).")

    ckpt_path = CKPT_PATH / ckpt_name
    if not ckpt_path.exists():
        disponiveis = "\n".join(f"   - {p.name}" for p in sorted(CKPT_PATH.glob("*.ckpt")))
        raise SystemExit(f"Checkpoint não encontrado: {ckpt_path}\nDisponíveis:\n{disponiveis}")

    if args.threshold is not None:
        threshold = float(args.threshold)
    else:
        if metrics.get("checkpoint") != ckpt_name:
            raise SystemExit(
                f"O threshold do JSON de métricas é do checkpoint '{metrics.get('checkpoint')}', "
                f"não de '{ckpt_name}'.\nPasse --threshold com o valor correto para este checkpoint."
            )
        threshold = float(metrics["threshold_max_f1_val"])

    print(f"\n  Checkpoint: {ckpt_name}")
    print(f"  Threshold:  {threshold:.4f}")

    model = TemporalFusionTransformer.load_from_checkpoint(str(ckpt_path), map_location="cpu")
    encoder_length = int(model.hparams["dataset_parameters"]["max_encoder_length"])
    print(f"  Janela do checkpoint: {encoder_length} (mínimo aceito na API: {encoder_length // 2})")

    # ── Dados e features ────────────────────────────────────────────────────
    print("\n[1/4] Carregando dados...")
    train_df, val_df, test_df = load_splits(encoder_length=encoder_length)
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    print("\n[2/4] Estatísticas por canal e validação das features...")
    stats_path = RESULTS_PATH / "feature_stats.json"
    if args.legacy_stats:
        stats = fit_amount_stats(all_df)
        print("  --legacy-stats: média/desvio recalculados com treino+val+teste")
    elif stats_path.exists():
        stats = load_stats(stats_path)
        print(f"  Estatísticas do treino: {stats_path}")
    else:
        raise SystemExit(
            f"Não achei {stats_path}. Ele é gravado pelo tft_model_v3.py ao fim do treino.\n"
            "Se este checkpoint é anterior a essa mudança, use --legacy-stats.")
    for ch, s in stats.items():
        print(f"    {ch:<12} mean={s['mean']:.4f}  std={s['std']:.4f}  n={s['n']:,}")
    validate_features(all_df, stats)
    save_stats(stats, out_dir / "feature_stats.json",
               note=("mean/std populacional (ddof=0) por canal, ajustados em treino+val+teste (legado)"
                     if args.legacy_stats else
                     "mean/std populacional (ddof=0) por canal, ajustados só no treino"))

    # ── Dataset e modelo ────────────────────────────────────────────────────
    print("\n[3/4] Dataset, checkpoint e parâmetros...")
    training, _ = make_dataset(train_df, encoder_length=encoder_length)

    model_reals = set(model.hparams.get("x_reals", []))
    model_cats = set(model.hparams.get("x_categoricals", []))
    if model_reals != set(training.reals) or model_cats != set(training.categoricals):
        raise SystemExit(
            "O checkpoint não é compatível com o dataset do Run 3.\n"
            f"   Só no modelo:  {sorted(model_reals - set(training.reals))}\n"
            f"   Só no dataset: {sorted(set(training.reals) - model_reals)}"
        )
    print("  ✅ Checkpoint compatível com o dataset.")

    params = training.get_parameters()
    with open(out_dir / "dataset_params.pkl", "wb") as f:
        pickle.dump(params, f)

    # Confere que o dataset reconstruído a partir dos parâmetros salvos se comporta
    # como o dataset original (mesmo número de janelas no teste).
    with open(out_dir / "dataset_params.pkl", "rb") as f:
        params_loaded = pickle.load(f)
    ds_a = TimeSeriesDataSet.from_parameters(
        params_loaded, test_df, stop_randomization=True, predict=False)
    ds_b = TimeSeriesDataSet.from_dataset(
        training, test_df, predict=False, stop_randomization=True, allow_missing_timesteps=True)
    print(f"  Janelas no teste: dos parâmetros salvos={len(ds_a):,} | do dataset original={len(ds_b):,}")
    if len(ds_a) != len(ds_b):
        print("  ⚠️  Os números de janelas diferem — me avise antes de seguir para o serviço.")

    # ── Artefatos finais ────────────────────────────────────────────────────
    print("\n[4/4] Gravando artefatos...")
    shutil.copy2(ckpt_path, out_dir / "tft_v3.ckpt")

    config = {
        "model": "TFT-v3",
        "checkpoint": ckpt_name,
        "threshold": round(threshold, 4),
        "threshold_rule": "max-F1 escolhido no conjunto de validação",
        "max_encoder_length": encoder_length,
        "min_encoder_length": encoder_length // 2,
        "max_prediction_length": 1,
        "channels": sorted(stats),
        "known_reals": KNOWN_REALS,
        "feature_columns": FEATURE_COLUMNS,
        "test_metrics_reference": metrics.get("test"),
    }
    with open(out_dir / "service_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Artefatos do serviço em: {out_dir}")
    for p in sorted(out_dir.iterdir()):
        print(f"    {p.name:<24} {p.stat().st_size / 1e6:>7.2f} MB")


if __name__ == "__main__":
    main()
