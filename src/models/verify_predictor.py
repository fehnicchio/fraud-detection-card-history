"""
verify_predictor.py — Confere que o caminho do SERVIÇO (tft_predictor.py) dá o mesmo score
que o pipeline de AVALIAÇÃO do Run 3.

Para cada linha sorteada do conjunto de teste, monta a janela como o serviço receberia
(as N transações anteriores do canal + a atual, N = janela do checkpoint), pede o score ao TFTPredictor e compara com a
probabilidade salva em results/run3/test_proba.npy (gerada no treino/avaliação do Run 3).

Coloque em src/models/ e rode a partir da RAIZ do projeto:
    python src/models/verify_predictor.py
    python src/models/verify_predictor.py --n 40        # linhas por canal (default 20)

Passa se a maior diferença de score for menor que 1e-4 e nenhum alerta mudar de lado.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

warnings.filterwarnings("ignore")

import numpy as np

TOLERANCE = 1e-4
FIELDS = ["amount", "hour", "day_of_week"]


def main():
    parser = argparse.ArgumentParser(description="Compara serviço x avaliação do Run 3")
    parser.add_argument("--n", type=int, default=20, help="linhas sorteadas por canal (default: 20)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import pandas as pd
    from tft_model_v3 import RESULTS_PATH, load_splits
    from tft_predictor import TFTPredictor

    proba_path = RESULTS_PATH / "test_proba.npy"
    index_path = RESULTS_PATH / "test_index.csv"
    if not proba_path.exists() or not index_path.exists():
        raise SystemExit(f"Não achei {proba_path} e {index_path}. Eles são gerados pelo "
                         "tft_model_v3.py ao fim do treino (ou com --eval-only).")

    print("\n[1/3] Carregando dados e predictor...")
    predictor = TFTPredictor(RESULTS_PATH / "service")
    window = predictor.max_history
    train_df, val_df, test_df = load_splits(encoder_length=window)
    ref_proba = np.load(proba_path)
    ref_index = pd.read_csv(index_path)
    if len(ref_index) != len(ref_proba):
        raise SystemExit("test_proba.npy e test_index.csv são de rodadas diferentes; avalie de novo.")
    # Cada score salvo corresponde a uma transação (canal, time_idx), já com histórico completo
    position = {(c, int(t)): i for i, (c, t) in enumerate(zip(ref_index["channel"], ref_index["time_idx"]))}

    # histórico = transações anteriores do canal, incluindo o fim de treino/val (como na avaliação)
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    print(f"\n[2/3] Comparando {args.n} linhas por canal (janela de {window} + atual)...")
    rng = np.random.default_rng(args.seed)
    diffs, flips, times = [], 0, []
    thr = predictor.threshold

    for channel, grp in all_df.groupby("channel"):
        grp = grp.sort_values("time_idx").reset_index(drop=True)
        test_rows = np.flatnonzero(grp["time_idx"].isin(test_df.loc[test_df["channel"] == channel, "time_idx"])
                                   .to_numpy() & (np.arange(len(grp)) >= window))
        n = min(args.n, len(test_rows))
        for k in rng.choice(test_rows, n, replace=False):
            history = grp.iloc[k - window:k][FIELDS].to_dict("records")
            current = grp.iloc[k][FIELDS].to_dict()

            t0 = time.perf_counter()
            result = predictor.predict(channel, history, current)
            times.append(time.perf_counter() - t0)

            ref = float(ref_proba[position[(channel, int(grp.loc[k, "time_idx"]))]])
            diffs.append(abs(result["score"] - ref))
            flips += int((result["score"] >= thr) != (ref >= thr))

    diffs = np.array(diffs)
    print("\n[3/3] Resultado")
    print(f"    Comparações:            {len(diffs)}")
    print(f"    Maior diferença:        {diffs.max():.3e}")
    print(f"    Diferença média:        {diffs.mean():.3e}")
    print(f"    Alertas que mudaram:    {flips}")
    print(f"    Tempo por predição:     {np.mean(times) * 1000:.0f} ms (média) | {np.max(times) * 1000:.0f} ms (máx)")

    if diffs.max() < TOLERANCE and flips == 0:
        print("\n✅ O serviço reproduz a avaliação do Run 3.")
    else:
        print("\n❌ Há divergência entre o serviço e a avaliação. Não siga para a API; cole esta saída aqui.")


if __name__ == "__main__":
    main()
