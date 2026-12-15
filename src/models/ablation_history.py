"""
ablation_history.py — O TFT depende do histórico? E de qual histórico?

Pontua o teste duas vezes com o mesmo checkpoint:
  original    cada transação com as suas 48 anteriores do canal
  embaralhado cada transação com o histórico de OUTRA transação do mesmo canal,
              sorteada em qualquer ponto do teste (a transação atual não muda)

Leitura:
  - queda grande de PR-AUC  → o modelo usa o histórico;
  - e, se xgb_tx_channel_window (baselines.py) chega perto do TFT, o que o histórico traz é
    um resumo da vizinhança (ex.: "muitas transações noturnas de valor alto agora"), que na
    amostragem por linhas pode vir das rajadas de fraude que ficaram vizinhas no canal.
    Compare com um dataset gerado com --sampling block.

Uso (a partir da RAIZ do projeto):
    python src/models/ablation_history.py
    python src/models/ablation_history.py --ckpt "<arquivo .ckpt>" --repeats 3
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def shuffle_history(x: dict, gen: torch.Generator) -> dict:
    """Troca o encoder entre amostras do lote com o mesmo canal e o mesmo tamanho de histórico."""
    x = dict(x)
    enc = x["encoder_cont"].clone()
    group = x["groups"][:, 0]
    lengths = x["encoder_lengths"]
    for g in group.unique():
        for L in lengths[group == g].unique():
            idx = torch.nonzero((group == g) & (lengths == L)).flatten()
            if len(idx) > 1:
                perm = idx[torch.randperm(len(idx), generator=gen)]
                enc[idx] = x["encoder_cont"][perm]
    x["encoder_cont"] = enc
    return x


def run(model, loader, shuffle: bool, seed: int):
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            if shuffle:
                x = shuffle_history(x, gen)
            ps.append(model(x)["prediction"].reshape(-1).float().cpu())
            ys.append(y[0].reshape(-1).cpu())
    return torch.cat(ps).numpy(), torch.cat(ys).numpy().astype(int)


def main(argv=None):
    from pytorch_forecasting import TemporalFusionTransformer
    from tft_losses import WeightedBCELoss  # noqa: F401  (registra a loss do checkpoint)
    from tft_model_v3 import (CKPT_PATH, DATA_PATH, RESULTS_PATH, build_eval_dataset,
                              eval_loader, load_splits, make_dataset)

    parser = argparse.ArgumentParser(description="Ablação do histórico do TFT")
    parser.add_argument("--ckpt", default=None,
                        help="nome do .ckpt em results/tft_checkpoints_v3 "
                             "(padrão: o de results/run3/tft_v3_metrics.json)")
    parser.add_argument("--repeats", type=int, default=3, help="quantos sorteios do embaralhamento")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args(argv)

    ckpt = args.ckpt
    if ckpt is None:
        metrics = json.loads((RESULTS_PATH / "tft_v3_metrics.json").read_text(encoding="utf-8"))
        ckpt = metrics["checkpoint"]
    model = TemporalFusionTransformer.load_from_checkpoint(str(CKPT_PATH / ckpt), map_location="cpu")
    L = int(model.hparams["dataset_parameters"]["max_encoder_length"])

    train_df, val_df, test_df = load_splits(DATA_PATH, L)
    training, _ = make_dataset(train_df, encoder_length=L)
    ds, pos, _ = build_eval_dataset(training, test_df, pd.concat([train_df, val_df]))

    def metrics(p, y):
        return {"roc_auc": round(float(roc_auc_score(y, p)), 4),
                "pr_auc": round(float(average_precision_score(y, p)), 4)}

    # sem embaralhar o histórico, a ordem do loader não importa
    base = metrics(*run(model, eval_loader(ds, pos, args.batch_size), False, 0))
    # lotes sorteados: o histórico trocado vem de qualquer ponto do teste, não de vizinhos
    shuffled = [metrics(*run(model, eval_loader(ds, pos, args.batch_size, shuffle=True, seed=s), True, s))
                for s in range(args.repeats)]

    pr = np.array([m["pr_auc"] for m in shuffled])
    roc = np.array([m["roc_auc"] for m in shuffled])
    print(f"\nCheckpoint: {ckpt}")
    print(f"  {'histórico':<14}{'ROC-AUC':>10}{'PR-AUC':>10}")
    print(f"  {'original':<14}{base['roc_auc']:>10.4f}{base['pr_auc']:>10.4f}")
    print(f"  {'embaralhado':<14}{roc.mean():>10.4f}{pr.mean():>10.4f}   "
          f"(média de {args.repeats}; desvio PR-AUC {pr.std():.4f})")
    print(f"\n  Queda de PR-AUC sem o histórico verdadeiro: {base['pr_auc'] - pr.mean():+.4f}")

    out = RESULTS_PATH / "ablation_history.json"
    out.write_text(json.dumps({"checkpoint": ckpt, "original": base, "shuffled": shuffled},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Salvo em {out}")


if __name__ == "__main__":
    main()
