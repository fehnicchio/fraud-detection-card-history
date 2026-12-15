"""
diagnose_checkpoint.py — compara as variáveis que o checkpoint espera
com as variáveis do dataset montado hoje.

Coloque na MESMA pasta que tft_model.py e threshold_analysis.py e rode:
    python diagnose_checkpoint.py
"""

import sys
import warnings
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

warnings.filterwarnings("ignore")

from tft_model import CKPT_PATH
from threshold_analysis import load_best_checkpoint, load_and_prepare


def main():
    print("\n" + "=" * 60)
    print("  1) Checkpoints encontrados")
    print("=" * 60)
    for p in sorted(CKPT_PATH.glob("*.ckpt")):
        mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        size_mb = p.stat().st_size / 1e6
        print(f"  {p.name}  |  {size_mb:.1f} MB  |  {mtime}")

    print("\n" + "=" * 60)
    print("  2) Carregando modelo e dataset")
    print("=" * 60)
    model = load_best_checkpoint()
    training, _, _ = load_and_prepare()

    model_reals = list(model.hparams.get("x_reals", []))
    model_cats = list(model.hparams.get("x_categoricals", []))
    data_reals = list(training.reals)
    data_cats = list(training.categoricals)

    print("\n" + "=" * 60)
    print("  3) Variáveis contínuas (reals)")
    print("=" * 60)
    print(f"  Modelo espera: {len(model_reals)}")
    print(f"  Dataset tem:   {len(data_reals)}")
    print(f"\n  Modelo: {model_reals}")
    print(f"\n  Dataset: {data_reals}")
    print(f"\n  Só no modelo:  {sorted(set(model_reals) - set(data_reals))}")
    print(f"  Só no dataset: {sorted(set(data_reals) - set(model_reals))}")

    print("\n" + "=" * 60)
    print("  4) Variáveis categóricas")
    print("=" * 60)
    print(f"  Modelo espera: {model_cats}")
    print(f"  Dataset tem:   {data_cats}")
    print(f"  Só no modelo:  {sorted(set(model_cats) - set(data_cats))}")
    print(f"  Só no dataset: {sorted(set(data_cats) - set(model_cats))}")

    print("\n✅ Diagnóstico concluído.")


if __name__ == "__main__":
    main()