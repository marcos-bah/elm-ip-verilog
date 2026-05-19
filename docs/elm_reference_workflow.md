# Fluxo De Referencia Para Treinamento E Quantizacao Da ELM

Este documento descreve o fluxo usado para treinar a ELM em software, quantizar os parametros e gerar os valores carregaveis na IP Verilog.

## Ideia Central

A ELM usada neste projeto e uma rede feedforward de uma camada oculta. Os pesos entre entrada e camada oculta, assim como os biases ocultos, sao sorteados e ficam fixos. O treinamento calcula apenas os pesos da camada de saida.

Em forma matricial:

```text
H = g(X * W_in^T + b)
Beta = H^+ * T
Y = H * Beta
```

Na pratica, o script usa a forma regularizada:

```text
Beta = (H^T H + lambda I)^-1 H^T T
```

Quando o numero de neuronios ocultos e maior que o numero de amostras, o script usa a forma dual:

```text
Beta = H^T (H H^T + lambda I)^-1 T
```

Essa escolha evita depender de `numpy` e tambem torna o calculo mais estavel para exemplos pequenos.

## Arquivos Criados

- `scripts/elm_reference.py`: treina a ELM, quantiza em ponto fixo e exporta parametros.
- `examples/xor.csv`: dataset minimo para demonstracao.
- `build/elm_reference/xor_q8_8/model_float.json`: modelo em ponto flutuante.
- `build/elm_reference/xor_q8_8/model_q8_8.json`: parametros inteiros para a IP.
- `build/elm_reference/xor_q8_8/register_writes_sample0.vh`: chamadas `bus_write(...)` para testbench Verilog.
- `build/elm_reference/xor_q8_8/expected_sample0.vh`: saida esperada para o testbench Verilog.
- `build/elm_reference/xor_q8_8/register_writes_sample0.txt`: lista endereco/valor para carregamento por software.
- `build/elm_reference/xor_q8_8/summary.md`: resumo numerico.

## Passo A Passo

1. Prepare um CSV com uma coluna de rotulo.

```csv
x0,x1,label
0,0,0
0,1,1
1,0,1
1,1,0
```

2. Rode o treinamento e a quantizacao.

```bash
make train_demo
```

3. Para usar outro dataset, chame o script diretamente.

```bash
python3 scripts/elm_reference.py \
  --dataset caminho/dataset.csv \
  --label-column label \
  --task classification \
  --hidden 16 \
  --activation relu \
  --seed 11 \
  --ridge 1e-6 \
  --data-width 16 \
  --frac-bits 8 \
  --output-dir build/elm_reference/meu_modelo \
  --print-summary
```

4. Confira `summary.md` e `model_q8_8.json`.

5. Use `register_writes_sample0.vh` como base para carregar a IP no testbench.

6. Compare a saida da IP com `output_q` em `model_q8_8.json`.

7. Para validar automaticamente o modelo quantizado contra o RTL, rode:

```bash
make test_reference
```

## Como Isso Entra Na Dissertacao

O texto metodologico pode ser estruturado assim:

1. Treinamento em software: sortear `W_in` e `b`, montar `H` e resolver `Beta` por minimos quadrados regularizados.
2. Quantizacao: converter entradas, pesos, biases e saidas para Qm.n, inicialmente Q8.8.
3. Geracao de estimulos: produzir escritas no mapa de registradores da IP.
4. Validacao RTL: executar os mesmos vetores no testbench Verilog e comparar com o modelo quantizado.
5. Analise de erro: medir diferenca entre modelo float, modelo quantizado e RTL.
6. Analise PPA: variar `DATA_WIDTH`, `FRAC_BITS`, neuronios ocultos e grau de paralelismo.

## Referencias Reais

- Huang, G.-B.; Zhu, Q.-Y.; Siew, C.-K. "Extreme learning machine: Theory and applications." Neurocomputing, 70(1-3), 489-501, 2006. DOI: `10.1016/j.neucom.2005.12.126`. O artigo define a ELM como SLFN com parametros ocultos aleatorios e pesos de saida determinados analiticamente. Fonte: https://extreme-learning-machines.org/pdf/ELM-NC-2006.pdf

- Huang, G.-B.; Zhou, H.; Ding, X.; Zhang, R. "Extreme Learning Machine for Regression and Multiclass Classification." IEEE Transactions on Systems, Man, and Cybernetics, Part B, 42(2), 513-529, 2012. DOI: `10.1109/TSMCB.2011.2168604`. O artigo discute ELM para regressao e classificacao multiclasse e apresenta formulas regularizadas usadas neste fluxo. Fonte: https://www.extreme-learning-machines.org/pdf/ELM-Unified-Learning.pdf

- Frances-Villora, J. V. et al. "Hardware implementation of real-time Extreme Learning Machine in FPGA: Analysis of precision, resource occupation and performance." Computers & Electrical Engineering, 51, 139-156, 2016. DOI: `10.1016/j.compeleceng.2016.02.007`. O trabalho avalia ELM em FPGA como IP parametrizavel, incluindo precisao, recursos e desempenho. Fonte: https://www.sciencedirect.com/science/article/pii/S0045790616300222

- Tsukada, M.; Kondo, M.; Matsutani, H. "OS-ELM-FPGA: An FPGA-Based Online Sequential Unsupervised Anomaly Detector." HeteroPar, 2018. O artigo mostra uma aplicacao ELM/OS-ELM em FPGA para deteccao de anomalias, com representacao em ponto fixo e comparacao de throughput. Fonte: https://www.arc.ics.keio.ac.jp/~matutani/papers/tsukada_heteropar2018.pdf
