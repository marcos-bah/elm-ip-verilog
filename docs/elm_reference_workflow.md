# Fluxo De Referencia Para Treinamento E Quantizacao Da ELM

Este documento descreve um fluxo didatico para treinar a ELM em software, quantizar os parametros e gerar os valores carregaveis na IP Verilog. O script usa NumPy para operacoes matriciais e scikit-learn para metricas, porque essas bibliotecas sao amplamente documentadas e usadas em trabalhos de IA.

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

Essa escolha evita usar pseudoinversa diretamente no codigo e torna o exemplo mais estavel numericamente. No Python, a equacao linear e resolvida com `numpy.linalg.solve`, seguindo a pratica recomendada de resolver `A * Beta = B` em vez de calcular `A^-1` explicitamente.

## Arquivos Criados

- `scripts/elm_reference.py`: treina uma ELM XOR pequena com NumPy, calcula metricas com scikit-learn, quantiza em ponto fixo e exporta parametros.
- `examples/xor.csv`: dataset minimo para demonstracao.
- `build/elm_reference/xor_q8_8/register_writes_sample0.vh`: chamadas `bus_write(...)` para testbench Verilog.
- `build/elm_reference/xor_q8_8/expected_sample0.vh`: saida esperada para o testbench Verilog.
- `build/elm_reference/xor_q8_8/summary.md`: resumo numerico.

## Passo A Passo

1. Comece com um exemplo pequeno. O arquivo `examples/xor.csv` registra o mesmo XOR usado no topo do script.

```csv
x0,x1,label
0,0,0
0,1,1
1,0,1
1,1,0
```

2. Instale as dependencias Python.

```bash
python3 -m pip install -r requirements.txt
```

Em Ubuntu/Debian, caso `pip` ainda nao esteja disponivel:

```bash
sudo apt-get install python3-pip
```

3. Rode o treinamento e a quantizacao.

```bash
make train_demo
```

4. Para estudar outro dataset, comece duplicando o script e trocando as matrizes `X` e `T` no topo do arquivo. A generalizacao para leitura de CSV deve ser feita apenas depois que a metodologia basica estiver clara.

5. Confira `summary.md`.

6. Use `register_writes_sample0.vh` como base para carregar a IP no testbench.

7. Compare a saida da IP com a saida esperada em `expected_sample0.vh`.

8. Para validar automaticamente o modelo quantizado contra o RTL, rode:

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

- NumPy Developers. "numpy.linalg.solve." Documentacao oficial NumPy. Usada para resolver o sistema linear regularizado do calculo de `Beta`. Fonte: https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html

- NumPy Developers. "Random sampling." Documentacao oficial NumPy. Usada como referencia para `numpy.random.default_rng`, que torna o sorteio dos pesos ocultos reprodutivel. Fonte: https://numpy.org/doc/stable/reference/random/index.html

- scikit-learn Developers. "accuracy_score." Documentacao oficial scikit-learn. Usada para medir a acuracia das predicoes float e quantizadas. Fonte: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html
