# Detecção de fraude com Temporal Fusion Transformer

Este projeto dá a cada transação financeira uma nota de suspeita, de 0 a 1, e a transforma em alerta ou não alerta. O modelo olha a transação atual e as 48 anteriores do mesmo canal (cartão de crédito, e-commerce ou PIX) e é entregue como uma API REST.

## Sumário

- [Como funciona](#como-funciona)
- [Resultados](#resultados)
- [v2 - Histórico por cartão ou cliente](#v2--histórico-por-cartão-ou-cliente)
- [Dados](#dados)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Instalação](#instalação)
- [Como usar](#como-usar)
- [API](#api)
- [Como interpretar o resultado](#como-interpretar-o-resultado)
- [Conceitos em linguagem simples](#conceitos-em-linguagem-simples)
- [Limitações](#limitações)
- [Testes](#testes)

## Como funciona

```
transação atual + 48 anteriores do mesmo canal
                |
                v
   cálculo de 8 características por transação
   (valor, hora, dia da semana)
                |
                v
     Temporal Fusion Transformer
                |
                v
      score de 0 a 1  ->  score >= limiar (0.6615)?  ->  alerta: sim / não
```

1. **Dados.** Quatro fontes de transações são unificadas em um formato único e divididas por ordem de tempo em treino (70%), validação (15%) e teste (15%). A média e o desvio usados no z-score do valor vêm só do treino.
2. **Características.** Cada transação vira 8 números: o valor em três formas e a hora e o dia da semana em forma de círculo (seno e cosseno).
3. **Modelo.** Um Temporal Fusion Transformer lê a janela de 49 transações e produz o score da última.
4. **Limiar.** O limiar de 0.6615 foi escolhido na validação, no ponto que melhor equilibra acertos e alarmes falsos, e depois aplicado no teste sem ajustes.
5. **Serviço.** Uma API em FastAPI recebe o canal, o histórico e a transação atual, e devolve o score e o alerta.

## Resultados

Comparação no conjunto de teste temporal (24.000 transações, 11,7% de fraude). Todos os modelos treinam só no treino e escolhem o limiar na validação. As duas métricas abaixo não dependem do limiar.

| Modelo | ROC-AUC | PR-AUC |
|---|---|---|
| Sorteio aleatório (referência mínima) | 0.5013 | 0.1171 |
| Regressão logística (transação + canal) | 0.8169 | 0.3862 |
| XGBoost, só a transação | 0.8841 | 0.6029 |
| XGBoost, transação + canal | 0.8913 | 0.6090 |
| XGBoost, transação + canal + resumo das 48 anteriores do canal | 0.9086 | 0.6638 |
| **TFT** | **0.9041** | **0.6558** |

Papel do histórico no TFT (mesmo checkpoint, teste):

| Histórico | ROC-AUC | PR-AUC |
|---|---|---|
| Verdadeiro | 0.9041 | 0.6558 |
| Embaralhado (média de 3) | 0.8613 | 0.5199 |

Desempenho do TFT com o limiar 0.6615 (escolhido na validação), no teste:

| | Valor |
|---|---|
| Fraudes detectadas | 1.919 de 2.804 (recall de 68,4%) |
| Fraudes perdidas | 885 |
| Alertas que eram fraude (precisão) | 43,0% |
| Alarmes falsos | 2.545, entre 21.196 transações normais |
| F1 | 0.5281 |

PR-AUC do TFT por fonte (teste):

| Fonte | Transações | Fraude | PR-AUC |
|---|---|---|---|
| creditcard_kaggle | 6.072 | 0,6% | 0.0148 |
| fraud_train_test_test | 8.928 | 14,1% | 0.9263 |
| ieee_cis | 7.500 | 20,0% | 0.2853 |
| pix_fraud_br | 1.500 | 0,9% | 0.3644 |

## Resultados

Comparação no conjunto de teste temporal (24.000 transações, 11,7% de fraude). Todos os modelos treinam só no treino e escolhem o limiar na validação. As duas métricas abaixo não dependem do limiar.

| Modelo | ROC-AUC | PR-AUC |
|---|---|---|
| Sorteio aleatório (referência mínima) | 0.5013 | 0.1171 |
| Regressão logística (transação + canal) | 0.8169 | 0.3862 |
| XGBoost, só a transação | 0.8841 | 0.6029 |
| XGBoost, transação + canal | 0.8913 | 0.6090 |
| XGBoost, transação + canal + resumo das 48 anteriores do canal | 0.9086 | 0.6638 |
| **TFT** | **0.9041** | **0.6558** |

Papel do histórico no TFT (mesmo checkpoint, teste):

| Histórico | ROC-AUC | PR-AUC |
|---|---|---|
| Verdadeiro | 0.9041 | 0.6558 |
| Embaralhado (média de 3) | 0.8613 | 0.5199 |

Desempenho do TFT com o limiar 0.6615 (escolhido na validação), no teste:

| | Valor |
|---|---|
| Fraudes detectadas | 1.919 de 2.804 (recall de 68,4%) |
| Fraudes perdidas | 885 |
| Alertas que eram fraude (precisão) | 43,0% |
| Alarmes falsos | 2.545, entre 21.196 transações normais |
| F1 | 0.5281 |

PR-AUC do TFT por fonte (teste):

| Fonte | Transações | Fraude | PR-AUC |
|---|---|---|---|
| creditcard_kaggle | 6.072 | 0,6% | 0.0148 |
| fraud_train_test_test | 8.928 | 14,1% | 0.9263 |
| ieee_cis | 7.500 | 20,0% | 0.2853 |
| pix_fraud_br | 1.500 | 0,9% | 0.3644 |

Com o mesmo protocolo para todos os modelos, o XGBoost com um resumo das 48 transações anteriores do canal (PR-AUC 0.6638) fica no mesmo nível do TFT (0.6558). O ganho vem do histórico, não da arquitetura: o resumo da janela sobe a PR-AUC do XGBoost de 0.6090 para 0.6638, e embaralhar o histórico do TFT a derruba de 0.6558 para 0.5199. Mas esse é o histórico do canal, não o do cliente. Ele informa em que trecho da sequência a transação está e, no canal credit_card, de qual fonte vêm as vizinhas, o que não existiria num sistema real. A análise por fonte mostra que o desempenho é quase todo do Sparkov (PR-AUC 0.93). No Kaggle (0.01, com 0,56% de fraude), o modelo praticamente não separa as classes, e no IEEE-CIS (0.29, com 20% de fraude) fica pouco acima do acaso.

## v2 — Histórico por cartão ou cliente

A v1 mostrou que o histórico do canal funcionava sobretudo como detector de fonte. A v2 usa o histórico do **próprio cartão ou cliente**, com cada fonte num experimento separado, a base inteira com a taxa real de fraude e o split por data. Detalhes em [docs/V2.md](docs/V2.md).

- **Sparkov** (sintético, cartão de crédito): 1,85 milhão de transações e 999 cartões. Teste com 277 mil transações e 0,33% de fraude.
- **IEEE-CIS** (real, e-commerce): 590 mil transações, cliente identificado por um `uid` aproximado (`card1` + `addr1` + dia de início do cartão), com a tabela de identidade. Teste com 88 mil transações e 3,48% de fraude.

Modelos: XGBoost só com a transação (`xgb_tx`), com agregados do histórico (`xgb_hist`), com o conteúdo das últimas transações (`xgb_recent`), uma GRU sobre as últimas 15 transações e a combinação do melhor XGBoost com a GRU. Limiares escolhidos na validação. Entre colchetes, o intervalo de 95% por bootstrap.

**Sparkov**

| Modelo | ROC-AUC | PR-AUC | Recall com 1% de falsos positivos |
|---|---|---|---|
| XGBoost, só a transação | 0.9973 | 0.850 [0.833, 0.868] | 94,1% |
| XGBoost + agregados do histórico | 0.9985 | 0.923 [0.911, 0.934] | 96,5% |
| XGBoost + conteúdo recente | 0.9998 | 0.989 [0.984, 0.993] | 99,4% |
| GRU | 0.9997 | 0.988 [0.983, 0.992] | 99,7% |
| Combinação | 0.9999 | 0.993 [0.989, 0.996] | 99,8% |

Com o histórico embaralhado, a GRU cai de 0.988 para 0.222.

**IEEE-CIS**

| Modelo | ROC-AUC | PR-AUC | Recall com 1% de falsos positivos |
|---|---|---|---|
| XGBoost, só a transação | 0.8919 | 0.507 [0.488, 0.525] | 43,0% |
| XGBoost + agregados do histórico | 0.8921 | 0.507 [0.490, 0.529] | 43,1% |
| XGBoost + conteúdo recente | 0.8967 | 0.503 [0.486, 0.524] | 43,3% |
| GRU | 0.8616 | 0.423 [0.407, 0.440] | 39,1% |
| Combinação | 0.8940 | 0.493 [0.477, 0.512] | 42,4% |

Com o histórico embaralhado, a GRU fica em 0.424, praticamente igual.

## v3 — Serviço com histórico por cartão e decisão por custo

Serviço de detecção que recebe uma transação por vez, guarda o histórico de cada cartão (SQLite), calcula as features com o mesmo código do treino e devolve a probabilidade calibrada, a decisão e os motivos do alerta. Modelo: o XGBoost com conteúdo recente da v2, no Sparkov. Detalhes em [docs/V3.md](docs/V3.md).

A decisão usa o custo esperado: alerta quando `p × valor ≥ (1 − p) × custo de um alerta falso`. Com isso, o limiar depende do valor. Com o custo de alerta falso igual a 10, uma compra de 1.000 é alertada a partir de 1% de probabilidade, e uma de 5 só a partir de 67%.

Teste (277.859 transações, 924 fraudes, custo de alerta falso = 10):

| Política | Custo total | Valor fraudado pego | Alertas | Alertas falsos | Fraudes pegas |
|---|---|---|---|---|---|
| Sem modelo | 483.346 | 0% | 0 | 0 | 0 |
| Limiar fixo (max-F1) | 11.935 | 97,6% | 895 | 18 | 877 |
| Decisão por custo | 4.122 | 99,6% | 1.092 | 197 | 895 |

Sensibilidade ao custo de um alerta falso (o limiar fixo de max-F1 serve de comparação):

| Custo de um alerta falso | Custo (decisão por custo) | Custo (limiar fixo) | Economia | Alertas falsos | Fraudes pegas (de 924) |
|---|---|---|---|---|---|
| 5 | 2.810 | 11.845 | 76% | 284 | 903 |
| 10 | 4.122 | 11.935 | 65% | 197 | 895 |
| 25 | 5.819 | 12.205 | 52% | 131 | 886 |
| 50 | 8.039 | 12.655 | 36% | 109 | 883 |

Quanto mais caro o alerta falso, mais conservador o serviço fica: menos alertas falsos, e algumas fraudes baratas a mais aprovadas. O limiar fixo deixa passar fraudes que somam ~11.750 (cerca de 250 cada). A decisão por custo deixa passar 1.400 a 2.600, sempre as de menor valor.

Com o mesmo modelo, a decisão por custo reduz o prejuízo em 65% em relação ao limiar fixo. Ela aceita mais alertas falsos (0,07% das transações legítimas) para não deixar passar fraudes caras. No replay de 2.000 transações pelo caminho do serviço, a nota foi idêntica à da avaliação em lote. O serviço guarda um estado incremental por cartão e calcula os motivos só quando há alerta: 6,1 ms por transação em média num notebook (i7-6500U, CPU), contra 97 ms na primeira versão, que refazia as features sobre o histórico inteiro a cada chamada. Transações com alerta, que pagam o cálculo dos motivos, levam ~16 ms.


**Conclusões**

1. **O histórico do cliente importa quando a fraude aparece como comportamento.** No Sparkov, as fraudes vêm em rajadas no mesmo cartão. Ver as últimas transações levou a PR-AUC de 0.85 para 0.99.
2. **A vantagem estava nas features, não na rede de sequência.** Com o conteúdo das últimas transações (valor somado em 24 h, valores das anteriores, compras noturnas recentes), o XGBoost empatou com a GRU. A combinação dos dois ganha pouco, dentro do intervalo de confiança.
3. **Quando a base já entrega histórico, recalcular não ajuda.** No IEEE-CIS, as colunas `C` (contagens associadas ao cartão) e `D` (intervalos desde eventos anteriores) já resumem o histórico, e são as mais importantes do modelo. Ampliar as colunas levou a PR-AUC de 0.42 para 0.51, mas o histórico calculado por nós não acrescentou nada.
4. **Para um sistema real, a escolha é o XGBoost com features de histórico recente.** Ele treina em minutos em CPU, responde rápido e permite explicar cada alerta. A GRU não compensou.

O ROC-AUC de 0.89 no IEEE-CIS fica abaixo das melhores soluções da competição (~0.94–0.95). Parte da diferença vem das colunas `V1`–`V339`, que ainda não entraram (`--ieee-v`). Outra parte vem de técnicas que calculam médias e contagens usando a base inteira, inclusive o período de teste, o que não é possível em produção. Aqui todas as features usam só o passado de cada transação. Os conjuntos de teste também são diferentes, então a comparação é aproximada.


## Dados

O projeto unifica quatro fontes. Os arquivos brutos não estão no repositório: baixe-os nas fontes originais e coloque-os nos caminhos abaixo.

| Fonte | Canal | Arquivo esperado |
|---|---|---|
| Credit Card Fraud (Kaggle) | credit_card | `data/raw/creditcard.csv` |
| FraudTrain e FraudTest | credit_card | `data/raw/fraud-train-test/fraudTrain.csv` e `fraudTest.csv` |
| IEEE-CIS Fraud Detection | ecommerce | `data/raw/ieee-cis/train_transaction.csv` |
| Comprovantes PIX com anomalias | pix | `data/raw/pix-fraud/comprovantes_pix_10000_anomalias.csv` |

Cada fonte é limitada a 50 mil linhas, com no máximo 20% de fraudes. Por isso a taxa de fraude do projeto (cerca de 14% no treino) é muito maior que a de um sistema real. O resultado tem 160 mil transações: 112 mil no treino, 24 mil na validação e 24 mil no teste.

Características calculadas para cada transação:

| Característica | O que representa |
|---|---|
| `amount_log` | logaritmo do valor, para valores muito altos não dominarem |
| `amount_zscore` | quanto o valor se afasta da média do próprio canal |
| `amount_bin` | faixa do valor, de 0 a 4 (cortes em 50, 200, 1.000 e 5.000) |
| `hour_sin`, `hour_cos` | a hora do dia como posição em um círculo |
| `dow_sin`, `dow_cos` | o dia da semana como posição em um círculo |
| `is_weekend` | 1 para sábado e domingo |

## Estrutura do repositório

```
src/
  data/
    unified_schema.py            une as quatro fontes, faz a divisão por tempo e o z-score (fit no treino)
  models/
    tft_model_v3.py              treino e avaliação do TFT (métricas gerais, por canal e por fonte)
    tft_losses.py                função de perda com peso maior para fraude
    tft_features.py              cálculo das características a partir de dados brutos (usado também pelo serviço)
    baselines.py                 modelos de comparação, com o mesmo protocolo do TFT
    ablation_history.py          avalia o TFT com o histórico verdadeiro e com histórico embaralhado
    export_service_artifacts.py  gera os arquivos que a API precisa
    tft_predictor.py             núcleo de inferência usado pela API
    verify_predictor.py          confere que a API reproduz a avaliação
  service/
    app.py                       API FastAPI
    example_request.py           exemplo de chamada com uma transação real
    demo_scenarios.py            gera cenários de demonstração
scripts/
  analisar_temporal.py           resumo dos splits por canal e por fonte
tests/                           testes (pytest), com dados sintéticos
legacy/                          código das etapas anteriores, só para consulta
results/                         checkpoints, métricas e artefatos do serviço (fora do git)
```

## Instalação

Requer Python 3.12. Tudo roda em CPU.

```
python -m venv venv
venv\Scripts\activate                      # Windows
# source venv/bin/activate                 # Linux ou macOS

pip install -r requirements.txt            # ou requirements-lock.txt, com as versões exatas testadas
pip install -r requirements-dev.txt        # opcional: pytest e httpx, para os testes
```

O `pytorch-forecasting` fica fixo em 1.8.0 e o Lightning na série 2.4–2.6, porque o checkpoint e o `dataset_params.pkl` guardam objetos dessas bibliotecas e só carregam com versões compatíveis com as do treino.

## Como usar

Execute os comandos a partir da raiz do projeto.

**1. Preparar os dados**

```
python src/data/unified_schema.py
python src/data/unified_schema.py --sampling block     # alternativa: blocos contínuos de tempo
```

Gera `data/processed/unified/train_unified.csv`, `val_unified.csv`, `test_unified.csv` e `feature_stats.json` (média e desvio do valor por canal, calculados só no treino).

`--sampling rows` (padrão) repete a amostragem original: guarda as fraudes de cada fonte e sorteia transações normais até o limite. Isso infla a taxa de fraude, mas deixa as fraudes vizinhas na sequência do canal, e o histórico passa a mostrar rajadas de fraude que não existiriam com a densidade real. `--sampling block` pega um trecho contínuo de cada fonte e mantém a taxa e a densidade reais. Com a taxa real, bem menor, reveja `--pos-weight` no treino.

**2. Treinar o modelo**

```
python src/models/tft_model_v3.py --limit-train-batches 0.3
python src/models/tft_model_v3.py --seeds 42 43 44 --limit-train-batches 0.3
```

Salva o melhor checkpoint em `results/tft_checkpoints_v3/` e, em `results/run3/`, as métricas (gerais, por canal e por fonte), os scores de validação e teste e as estatísticas de z-score usadas.

Opções principais:

| Opção | Padrão | Para que serve |
|---|---|---|
| `--hidden-size`, `--attention-heads`, `--hidden-continuous-size` | 64, 2, 16 | tamanho do modelo. O Run 3 publicado usou 128, 4 e 32 (~4x mais parâmetros, ~2x mais lento em CPU) |
| `--encoder-length` | 48 | tamanho do histórico. Com 24, o passo de treino fica cerca de 2x mais rápido. A API passa a exigir metade desse valor |
| `--limit-train-batches` | 1.0 | fração dos lotes por época. As janelas se sobrepõem, então 0.3 perde pouco e corta o tempo da época |
| `--monitor` | val_pr_auc | métrica do early stopping e do checkpoint (`val_loss` reproduz o critério antigo) |
| `--patience` | 5 | épocas sem melhora até parar |
| `--seeds` | 42 | várias sementes: o JSON traz média e desvio no teste, e o checkpoint servido é o de melhor PR-AUC na validação |
| `--threads` | automático | `torch.set_num_threads`. Num CPU de 2 núcleos e 4 threads, compare 2 e 4 |
| `--max-epochs` | 50 | limite de épocas |
| `--eval-only <ckpt>` | | só avalia um checkpoint existente |

**Comparar com os modelos de referência e medir o papel do histórico**

```
python src/models/baselines.py
python src/models/ablation_history.py
```

`baselines.py` treina todos os modelos só no treino e escolhe o limiar na validação, como o TFT. Entre eles estão o XGBoost com canal (`xgb_tx_channel`) e o XGBoost com canal e resumo das 48 transações anteriores do canal (`xgb_tx_channel_window`). Se o segundo chegar perto do TFT, o ganho vem do histórico e não da arquitetura.

`ablation_history.py` pontua o teste com o histórico verdadeiro e com o histórico de outra transação do mesmo canal. A queda de PR-AUC mostra o quanto o modelo depende do histórico.

**3. Gerar os arquivos da API**

```
python src/models/export_service_artifacts.py
```

Valida que as características são recalculadas exatamente como no treino e grava, em `results/run3/service/`, o checkpoint, os parâmetros do dataset, as estatísticas por canal e o limiar. O tamanho do histórico vem do próprio checkpoint.

Checkpoints treinados antes desta versão usavam z-score com treino+val+teste. Para exportá-los, use `--legacy-stats` com os CSVs gerados naquela época.

**4. Conferir o serviço**

```
python src/models/verify_predictor.py
```

Compara o score da API com o da avaliação em transações reais do teste, usando `results/run3/test_index.csv` para achar cada transação. O esperado é a mensagem de que o serviço reproduz a avaliação.

**5. Subir a API**

```
uvicorn app:app --app-dir src/service --port 8000
```

Espere a mensagem "Modelo carregado e aquecido". A documentação interativa fica em `http://localhost:8000/docs`.

**6. Fazer uma chamada**

Em outro terminal:

```
python src/service/example_request.py --channel ecommerce --fraud
python src/service/demo_scenarios.py
```

O primeiro usa a primeira fraude real do canal no teste. O segundo monta cenários de demonstração (detectada, perdida, falso alarme) e grava os pedidos em `demo_payloads/`.

## API

| Método | Rota | Função |
|---|---|---|
| GET | `/health` | mostra modelo, limiar, canais aceitos e tamanho do histórico |
| POST | `/predict` | pontua uma transação |

**Pedido para `/predict`**

O `history` tem de 24 a 48 transações anteriores do mesmo canal (com a janela padrão; o `/health` mostra os limites do modelo carregado), da mais antiga para a mais recente. Se vier mais que o máximo, as mais recentes são usadas. O histórico não precisa de rótulo de fraude.

```json
{
  "channel": "ecommerce",
  "history": [
    {"amount": 120.50, "hour": 14, "day_of_week": 2},
    {"amount": 89.90, "hour": 15, "day_of_week": 2}
  ],
  "current": {"amount": 3500.00, "hour": 3, "day_of_week": 2}
}
```

O exemplo acima está abreviado: o `history` real precisa de pelo menos 24 itens.

| Campo | Regra |
|---|---|
| `channel` | `credit_card`, `ecommerce` ou `pix` |
| `amount` | número maior ou igual a zero |
| `hour` | inteiro de 0 a 23 |
| `day_of_week` | inteiro de 0 (segunda) a 6 (domingo) |

**Resposta**

```json
{
  "channel": "ecommerce",
  "score": 0.7421,
  "threshold": 0.6615,
  "alert": true,
  "history_used": 48,
  "model": "TFT-v3"
}
```

Entradas inválidas (histórico com menos de 24 itens, canal desconhecido, hora fora da faixa) retornam status 422 com uma mensagem explicando o problema.

## Como interpretar o resultado

- **score**: a saída do modelo. Serve para ordenar transações da mais para a menos suspeita. Não é uma probabilidade: um score de 0.74 não significa 74% de chance de fraude.
- **threshold**: o limiar de decisão. Se o score for maior ou igual a ele, há alerta.
- **alert**: o resultado da comparação entre score e limiar.

Dois tipos de erro são inevitáveis:

- **Falso negativo**: uma fraude que não gerou alerta. Acontece, por exemplo, com uma fraude de score 0.64 diante de um limiar de 0.6615.
- **Falso positivo**: uma transação normal que gerou alerta.

Baixar o limiar detecta mais fraudes e gera mais alarmes falsos; subir faz o contrário. O limiar fica em `results/run3/service/service_config.json` (campo `threshold`) e pode ser alterado reiniciando o servidor. O script `demo_scenarios.py` mostra, com os dados de teste, o efeito de cada limiar.

## Conceitos em linguagem simples

**Modelo de referência (baseline).** Uma solução simples usada como ponto de comparação. Serve para saber se um modelo mais complexo realmente vale o esforço.

**Precisão e recall.** De todos os alertas disparados, a precisão diz quantos eram fraude de verdade. De todas as fraudes que existiam, o recall diz quantas foram detectadas. **F1** é um único número que combina os dois e só é alto quando ambos são razoáveis.

**ROC-AUC.** Sorteie uma fraude e uma transação normal. A ROC-AUC é a chance de o modelo dar o score maior para a fraude. 0.5 equivale a um sorteio e 1.0 é perfeito.

**PR-AUC.** Ordene as transações da mais para a menos suspeita e percorra a lista. A PR-AUC resume o quanto os alertas no topo da lista são mesmo fraude. Com fraude rara, é mais exigente e mais informativa que a ROC-AUC. Um modelo aleatório fica próximo da taxa de fraude, cerca de 0.12 neste teste.

**Seno e cosseno para hora e dia.** A hora 23 e a hora 0 estão a uma hora de distância, mas, como números, parecem estar a 23 de distância. Para o modelo entender que o relógio é um círculo, cada hora vira um ponto nele, representado por dois números (seno e cosseno). Assim 23h e 0h ficam vizinhas (distância 0,26) e 0h e 12h ficam opostas (distância 2,0). Os dois números são necessários porque, sozinho, o seno dá o mesmo valor para duas horas diferentes (por exemplo, 3h e 9h).

## Testes

```
pytest                 # tudo, ~20 s em CPU
pytest -m "not slow"   # sem o teste de ponta a ponta
```

Os testes geram dados brutos sintéticos no formato das quatro fontes. Eles cobrem o split sem sobreposição, o z-score só no treino, a reprodução das features pelo serviço, o loader do PIX e o contrato da API. O teste de ponta a ponta treina um TFT minúsculo, exporta, confere que o serviço reproduz a avaliação e roda a ablação e os baselines.

## Limitações

- As fontes de dados são misturadas e amostradas, e a taxa de fraude é inflada. Com 1% de fraude real, a mesma capacidade de detecção resultaria em uma precisão da ordem de 5%, uma estimativa de ordem de grandeza.
- O histórico de 48 transações é do canal inteiro, não de um cliente. O modelo não conhece o comportamento individual de quem comprou.
- O modelo só vê valor, hora e dia da semana. Fraudes com valor e horário comuns são difíceis de separar de compras normais.
- Em duas fontes, a hora não é a do relógio: no Kaggle Credit Card e no IEEE-CIS, o tempo é contado a partir de uma referência desconhecida. No Kaggle, que cobre dois dias, `day_of_week` só vale 0 ou 1, e `is_weekend` é sempre 0.
- O canal credit_card junta o Kaggle e o Sparkov. Pelos timestamps, os dois dias do Kaggle (1 a 3 de setembro de 2013) caem dentro do período do Sparkov, como um bloco de 50 mil transações. Como o split é feito por posição dentro do canal, a validação desse canal ficou só com transações do Kaggle, e o teste com uma mistura das duas fontes. O limiar e o early stopping foram escolhidos sem nenhuma transação do Sparkov, a fonte em que o modelo tem o melhor desempenho. O histórico do canal também reflete de qual fonte vêm as transações vizinhas.
- Os resultados publicados vêm de uma única execução de treino; use `--seeds` para medir a variação.
- A taxa de fraude varia entre treino (14,1%), validação (6,8%) e teste (11,7%), principalmente porque a validação do canal credit_card ficou só com transações do Kaggle, que tem 0,6% de fraude.