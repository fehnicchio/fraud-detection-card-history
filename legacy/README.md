# Código legado

Arquivos das etapas anteriores do projeto, guardados só para consulta. Não fazem parte do
pipeline atual, não são testados e alguns dependem de caminhos e arquivos que não existem mais.

| Arquivo | O que era |
|---|---|
| `models/tft_model.py` | TFT Run 2 (o valor da transação atual não entrava no decoder) |
| `models/threshold_analysis.py` | análise de limiar do Run 2; importa `tft_model.py` |
| `models/check_decoder_inputs.py`, `models/diagnose_checkpoint.py` | diagnósticos do Run 2 |
| `models/test_tft_integration.py` | smoke test do Run 2 (os testes atuais ficam em `tests/`) |
| `models/lstm_model.py` | LSTM de referência |
| `data/preprocessor.py` | pré-processamento antigo, só do Kaggle Credit Card |
| `notebooks/01_exploratory_analysis.py` | EDA do Kaggle Credit Card (usa `data/processed/windows.csv`, do pré-processamento antigo) |
| `diag_csv.py` | teste avulso de conversão de datas do PIX |

Para rodar algum deles, instale também `matplotlib` e `seaborn`, que não estão mais no
`requirements.txt`.
