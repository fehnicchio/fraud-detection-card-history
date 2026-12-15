"""
check_decoder_inputs.py — confere quais variáveis o TFT enxerga no passo
de predição (decoder) e como o time_idx é escalado.

Coloque na MESMA pasta que tft_model.py e threshold_analysis.py e rode:
    python check_decoder_inputs.py
"""

import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

warnings.filterwarnings("ignore")

# IMPORTANTE: o checkpoint foi salvo com a loss registrada como
# __main__.WeightedBCELoss (treino rodado via `python tft_model.py`).
# Esta importação coloca a classe no __main__ deste script, o que o
# load_from_checkpoint precisa para reconstruir o modelo.
from tft_model import WeightedBCELoss  # noqa: F401
from threshold_analysis import load_best_checkpoint, load_and_prepare

CKPT_NAME = "tft-epoch=07-val_loss=0.0012.ckpt"


def main():
    model = load_best_checkpoint(CKPT_NAME)
    training, val_df, test_df = load_and_prepare()

    print("\n" + "=" * 60)
    print("  1) Variáveis por bloco do modelo (hparams)")
    print("=" * 60)
    for key in sorted(model.hparams.keys()):
        if any(s in key for s in ("encoder", "decoder", "static", "x_reals")):
            print(f"  {key}: {model.hparams[key]}")

    print("\n" + "=" * 60)
    print("  2) time_idx: faixa por split e escala aprendida")
    print("=" * 60)
    for nome, df in (("val", val_df), ("teste", test_df)):
        g = df.groupby("channel")["time_idx"].agg(["min", "max"])
        print(f"\n  {nome}:\n{g.to_string()}")

    scaler = training.scalers.get("time_idx") if hasattr(training, "scalers") else None
    print(f"\n  Scaler do time_idx: {scaler}")
    for attr in ("mean_", "scale_", "center_"):
        if scaler is not None and hasattr(scaler, attr):
            print(f"    {attr}: {getattr(scaler, attr)}")

    print("\n✅ Verificação concluída.")


if __name__ == "__main__":
    main()