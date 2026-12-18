# Detecção de fraude com histórico por cartão

[![testes](https://github.com/fehnicchio/fraud-detection-card-history/actions/workflows/tests.yml/badge.svg)](https://github.com/fehnicchio/fraud-detection-card-history/actions/workflows/tests.yml)

Serviço de detecção de fraude em transações de cartão que olha o **histórico do próprio cartão**, decide **pelo custo** de cada erro e **explica** cada alerta. Inclui o ciclo de vida do modelo: rótulos que chegam com atraso (chargebacks), retreino disparado por sinais de mudança e troca de modelo só com ganho comprovado. Tudo roda em CPU, num notebook comum.

O projeto começou como um estudo de Temporal Fusion Transformer (o nome antigo do repositório era `time-series-transformer`). As comparações mostraram que o ganho vinha do histórico, não da arquitetura. O modelo final é um XGBoost com features de histórico recente, e o TFT ficou como a primeira etapa da história (ver [Evolução do projeto](#evolução-do-projeto)).

## O que o serviço faz

```
transação ──► estado do cartão (SQLite) ──► features ──► XGBoost ──► probabilidade calibrada
                 │ contagens, somas,                                        │
                 │ últimas compras,                         alerta se  p × valor ≥ (1 − p) × custo de alerta falso
                 │ comerciantes vistos                                      │
                 ▼                                                          ▼
          atualizado na mesma                                 decisão + motivos do alerta
          transação do banco                     ("1.420,10 gastos na última hora", "valor 14x o típico do cartão")
```

- **Histórico por cartão sem reler o passado.** Cada cartão tem um estado incremental, e uma transação é pontuada em ~6 ms num i7-6500U (~16 ms quando há alerta e os motivos são calculados). A nota é idêntica à da avaliação em lote, conferida transação a transação.
- **Decisão por custo.** Aprovar uma fraude custa o valor dela; alertar uma compra legítima custa um valor configurável. Compras caras são alertadas com menos certeza, e as baratas pedem mais.
- **Motivos em texto** para cada alerta, a partir da contribuição de cada feature no XGBoost.
- **Ciclo de retreino.** Rótulos com 30 dias de atraso, gatilhos (deriva das notas, taxa de alerta, recall nos chargebacks, idade do modelo), portão campeão × desafiante com bootstrap, versões e recarga sem reiniciar a API.

## Demonstração rápida

Precisa do Python 3.12 e do dataset Sparkov ([Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection), no Kaggle). Coloque `fraudTrain.csv` e `fraudTest.csv` em `data/raw/fraud-train-test/`.

```bash
pip install -r requirements.txt
python src/v2/data_v2.py --source sparkov       # features por cartão (~1 min)
python src/v3/train_v3.py                       # modelo, calibração e políticas (~4 min)
python src/v3/demo_v3.py                        # uma semana de compras normais e uma rajada de madrugada
uvicorn app_v3:app --app-dir src/v3 --port 8001 # API: http://localhost:8001/docs
```

A demo cria um cartão novo, faz compras comuns por alguns dias e, depois, uma rajada de compras online caras de madrugada. Para cada transação, mostra a probabilidade, o limiar daquele valor, a decisão e, nos alertas, os motivos.

## Resultados principais

Todos os números são do teste, que não foi usado em nenhuma escolha (limiares, early stopping e calibração usam a validação).

**Decisão por custo (Sparkov, out–dez/2020, 277.859 transações, 924 fraudes, custo de alerta falso = 10)**

| Política | Custo total | Valor fraudado pego | Alertas | Alertas falsos | Fraudes pegas |
|---|---|---|---|---|---|
| Sem modelo | 483.346 | 0% | 0 | 0 | 0 |
| Limiar fixo (max-F1) | 11.935 | 97,6% | 895 | 18 | 877 |
| **Decisão por custo** | **4.122** | **99,6%** | 1.092 | 197 | 895 |

Com o mesmo modelo, decidir por custo reduz o prejuízo em 65% em relação a um limiar fixo. A economia vai de 76% a 36% conforme o custo do alerta falso varia de 5 a 50 ([docs/V3.md](docs/V3.md)). O limiar fixo deixa passar fraudes que somam ~11.750, e a decisão por custo, entre 1.400 e 2.600, sempre as de menor valor.

**O histórico do cartão (Sparkov, PR-AUC com intervalo de 95%)**

| Modelo | PR-AUC | Recall com 1% de falsos positivos |
|---|---|---|
| XGBoost, só a transação | 0.850 [0.833, 0.868] | 94,1% |
| XGBoost + agregados do histórico | 0.923 [0.911, 0.934] | 96,5% |
| XGBoost + conteúdo das últimas transações | **0.989** [0.984, 0.993] | 99,4% |
| GRU sobre as últimas 15 transações | 0.988 [0.983, 0.992] | 99,7% |

No IEEE-CIS (e-commerce real), as colunas `C` e `D` da base já resumem o histórico, e o histórico calculado aqui não acrescentou nada: a PR-AUC ficou em ~0.51 com ou sem ele ([docs/V2.md](docs/V2.md)).

**Tempo por transação no serviço (i7-6500U, CPU)**

| Versão | Média | p95 |
|---|---|---|
| v3.0: recalcula as features sobre o histórico inteiro | 97,3 ms | 132,8 ms |
| v3.1: estado incremental por cartão | 16,6 ms | 18,3 ms |
| v3.2: motivos só nos alertas | **6,1 ms** | **7,6 ms** |

**Retreino (simulação de junho a dezembro de 2020, rótulos com 30 dias de atraso)**

| Cenário | Modelo fixo | Retreino mensal | Retreino por gatilho |
|---|---|---|---|
| Sparkov como é (sem deriva) | **14.159** | 15.118 | 14.329 |
| Deriva artificial em 01/09 (experimento controlado) | 96.663 | **87.538** | 88.900 |

Sem deriva, retreinar não ajuda, e o portão e os gatilhos evitam a maior parte do prejuízo de trocar de modelo à toa. Com deriva, os gatilhos detectaram a mudança (taxa de alerta em 19/09, recall nos chargebacks em 19/10), e o retreino recuperou parte do custo, limitado pelo atraso dos rótulos ([docs/V3.md](docs/V3.md)).

## Evolução do projeto

Cada etapa respondeu uma pergunta e deixou uma tag no git.

| Etapa | Pergunta | Resposta |
|---|---|---|
| **v1** (`v1`) | Um TFT detecta fraude melhor olhando as 48 transações anteriores do canal? | Não. Com a avaliação corrigida, um XGBoost com o mesmo histórico resumido empatou (PR-AUC 0.664 contra 0.656). O histórico do canal funcionava como detector de fonte: os dois dias do Kaggle caíam no meio do período do Sparkov, e a validação do canal de cartão ficou só com Kaggle. [docs/V1.md](docs/V1.md) |
| **v2** (`v2.1`) | O histórico do próprio cartão ajuda? E um modelo de sequência aproveita melhor esse histórico? | Sim, quando a fraude aparece como comportamento: no Sparkov, a PR-AUC foi de 0.85 para 0.99. Um XGBoost com o conteúdo das últimas transações empatou com a GRU. No IEEE-CIS, a base já traz o histórico resumido. [docs/V2.md](docs/V2.md) |
| **v3** (`v3` a `v3.4`) | Como transformar isso num serviço? | Decisão por custo (−65% de prejuízo), estado incremental por cartão (6 ms), motivos dos alertas, e um ciclo de retreino que só troca o modelo quando há ganho comprovado. [docs/V3.md](docs/V3.md) |

Por que o TFT saiu: ele não ganhou do XGBoost com o mesmo histórico, só pontua transações com histórico mínimo (no IEEE-CIS, muitos clientes têm 1 a 3 transações) e era, de longe, o mais lento em CPU. Para um serviço, o XGBoost com features de histórico treina em minutos, responde em milissegundos e explica cada decisão.

## Estrutura do repositório

```
src/
  v2/                  histórico por cartão: dados, features e comparação de modelos
    data_v2.py           Sparkov e IEEE-CIS, features só com o passado, split por data
    run_v2.py            XGBoost (sem/com histórico), GRU e combinação; ablação do histórico
    seq_model.py         GRU sobre as últimas transações do cartão
  v3/                  o serviço
    train_v3.py          modelo final, calibração e comparação de políticas de decisão
    app_v3.py            API (FastAPI): /transactions, /label, /monitor, /admin/reload
    incremental.py       estado por cartão e features sem reler o histórico
    scorer.py            nota, decisão e motivos
    store.py             SQLite: transações, retornos e estado dos cartões
    replay_v3.py         confere o serviço contra a avaliação em lote e mede o tempo
    demo_v3.py           demonstração
    lifecycle.py         rótulos com atraso, gatilhos, portão, versões
    simulate_v3.py       simulação do retreino ao longo do tempo
    seed_store_v3.py     carrega histórico e chargebacks no banco do serviço
    retrain_v3.py        retreino a partir do banco (agendável com --if-needed)
  data/, models/, service/   v1 (TFT com histórico do canal), mantida para reproduzir a v1
docs/                  V1.md, V2.md, V3.md: detalhes e resultados de cada etapa
tests/                 pytest com dados sintéticos (não precisa dos CSVs)
legacy/                código de etapas anteriores à v1, só para consulta
```

## Instalação

Python 3.12. Tudo roda em CPU.

```bash
python -m venv venv
source venv/Scripts/activate        # Windows (Git Bash); no Linux/macOS: source venv/bin/activate
pip install -r requirements.txt     # ou requirements-lock.txt, com as versões exatas testadas
pip install -r requirements-dev.txt # opcional: pytest e httpx, para os testes
```

O `pytorch-forecasting` e o Lightning só são usados pela v1 e pelos testes dela. O `pytorch-forecasting` fica fixo em 1.8.0, e é ele que segura o pandas na série 3.0.

## Dados

| Base | Usada em | Onde colocar |
|---|---|---|
| [Sparkov](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (sintético, cartão de crédito) | v1, v2, v3 | `data/raw/fraud-train-test/fraudTrain.csv` e `fraudTest.csv` |
| [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (e-commerce real) | v1, v2 | `data/raw/ieee-cis/train_transaction.csv` e, opcional, `train_identity.csv` |
| [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | v1 | `data/raw/creditcard.csv` |
| Comprovantes PIX com anomalias | v1 | `data/raw/pix-fraud/comprovantes_pix_10000_anomalias.csv` |

Os dados e os resultados não vão para o git.

## Como rodar cada etapa

```bash
# v2: comparação de modelos com histórico por cartão
python src/v2/data_v2.py --source sparkov        # ou --source ieee (--ieee-v inclui V1–V339)
python src/v2/run_v2.py --source sparkov

# v3: serviço
python src/v3/train_v3.py --fp-cost 10           # custo de um alerta falso
python src/v3/replay_v3.py                       # serviço × lote: nota idêntica? quanto tempo?
uvicorn app_v3:app --app-dir src/v3 --port 8001

# v3: ciclo de retreino
python src/v3/simulate_v3.py --fast                          # fixo × mensal × por gatilho
python src/v3/simulate_v3.py --fast --drift-at 2020-09-01    # com deriva artificial
python src/v3/seed_store_v3.py --until 2021-01-01 --replace  # histórico e chargebacks no banco
python src/v3/retrain_v3.py --fast --if-needed               # retreina só se algum gatilho disparar
curl -X POST http://localhost:8001/v3/admin/reload           # a API passa a usar o modelo promovido
```

Para reproduzir a v1, veja [docs/V1.md](docs/V1.md).

## Testes

```bash
pytest                    # tudo, ~1 min em CPU
pytest -m "not slow"      # sem os testes de ponta a ponta
```

Os testes geram dados sintéticos no formato das bases. Eles cobrem, entre outros pontos:
- **sem vazamento:** cortar o futuro não muda nenhuma feature;
- **paridade:** o estado incremental reproduz as features do lote bit a bit, e o serviço reproduz a nota da avaliação;
- **API:** o contrato, a transação atrasada e a idempotência;
- **decisão por custo e portão:** a regra de decisão e o bootstrap;
- **ciclo de retreino:** os gatilhos, a simulação e o retreino pelo banco.

O GitHub Actions roda tudo em Linux e Windows a cada push.

## Limitações

- **O Sparkov é sintético.** As fraudes dele seguem padrões simples, então os números absolutos (PR-AUC de 0.99) não se transferem para dados reais. O que se transfere são as comparações e o sistema. No IEEE-CIS, que é real, a PR-AUC fica em ~0.51.
- **O serviço usa os campos do Sparkov** (cartão, valor, comerciante, categoria, localização). Para outra base, é preciso treinar com os dados dela.
- **O SQLite e o lock global servem para demonstração.** Com vários processos, o estado iria para um Redis ou banco com controle de concorrência por cartão.
- **O retreino é disparado por script** (`retrain_v3.py --if-needed`), pensado para um agendador como cron ou Quartz, e não pela própria API.
- **O portão reamostra transações, mas as fraudes vêm em rajadas por cartão.** Isso deixa o bootstrap otimista. O próximo passo é reamostrar por cartão ([docs/V3.md](docs/V3.md)).
