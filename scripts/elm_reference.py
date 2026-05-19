#!/usr/bin/env python3

from pathlib import Path
import sys

try:
    import numpy as np
    from sklearn.metrics import accuracy_score, mean_squared_error
except ModuleNotFoundError as error:
    print(
        "Dependencia Python ausente. Instale com: "
        "python3 -m pip install -r requirements.txt",
        file=sys.stderr,
    )
    raise SystemExit(1) from error


# =============================================================================
# Modelo de referencia em software para a IP ELM
# =============================================================================
#
# Este script e propositalmente pequeno e muito comentado, porque ele serve como
# ponte entre a teoria da dissertacao e o testbench Verilog.
#
# Bibliotecas usadas:
# - NumPy: operacoes matriciais, algebra linear e quantizacao vetorizada.
# - scikit-learn: metricas de validacao amplamente usadas em IA.
#
# A ideia e demonstrar o fluxo completo em um problema XOR:
# 1. Definir os dados de entrada X e alvos T.
# 2. Sortear pesos e biases da camada oculta.
# 3. Calcular a matriz H da camada oculta.
# 4. Calcular os pesos de saida Beta por minimos quadrados regularizados.
# 5. Quantizar tudo para Q8.8, que e o formato usado pela IP.
# 6. Gerar arquivos .vh para carregar a IP no testbench Verilog.


# -----------------------------------------------------------------------------
# Dataset XOR
# -----------------------------------------------------------------------------
#
# X tem quatro amostras e duas entradas por amostra.
# T e a saida desejada. O XOR vale 1 quando as entradas sao diferentes.
X = np.array(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ],
    dtype=np.float64,
)

T = np.array(
    [
        [0.0],
        [1.0],
        [1.0],
        [0.0],
    ],
    dtype=np.float64,
)


# -----------------------------------------------------------------------------
# Parametros da ELM
# -----------------------------------------------------------------------------
#
# A ELM usada aqui e uma rede de uma camada oculta:
#
#   H = g(X * W_in^T + b)
#   Y = H * Beta
#
# W_in e b sao sorteados e permanecem fixos.
# Somente Beta e calculado durante o treinamento.
INPUTS = 2
HIDDEN = 8
OUTPUTS = 1

SEED = 11
RIDGE = 1e-6
WEIGHT_SCALE = 1.0


# -----------------------------------------------------------------------------
# Parametros de ponto fixo
# -----------------------------------------------------------------------------
#
# Q8.8 em 16 bits:
# - 8 bits para parte inteira com sinal.
# - 8 bits para parte fracionaria.
# - 1.0 vira 256.
# - 0.5 vira 128.
DATA_WIDTH = 16
FRAC_BITS = 8
SCALE = 1 << FRAC_BITS


# -----------------------------------------------------------------------------
# Mapa de registradores da IP
# -----------------------------------------------------------------------------
#
# Estes enderecos precisam bater com rtl/elm_ip.v.
# O script gera chamadas bus_write(...) para o testbench.
BASE_INPUT = 0x0100
BASE_INPUT_WEIGHTS = 0x1000
BASE_HIDDEN_BIAS = 0x2000
BASE_OUTPUT_WEIGHTS = 0x3000


# -----------------------------------------------------------------------------
# Arquivos gerados
# -----------------------------------------------------------------------------
OUTPUT_DIR = Path("build/elm_reference/xor_q8_8")
REGISTER_WRITES_FILE = OUTPUT_DIR / "register_writes_sample0.vh"
EXPECTED_OUTPUT_FILE = OUTPUT_DIR / "expected_sample0.vh"
SUMMARY_FILE = OUTPUT_DIR / "summary.md"


def relu(values):
    """Aplica ReLU: valores negativos viram zero."""
    return np.maximum(values, 0.0)


def train_elm():
    """Treina a ELM em ponto flutuante usando NumPy."""

    # default_rng e a API moderna de numeros pseudoaleatorios do NumPy.
    # A seed fixa torna o experimento reprodutivel na dissertacao.
    rng = np.random.default_rng(SEED)

    # Pesos de entrada: matriz HIDDEN x INPUTS.
    # Cada linha representa um neuronio oculto.
    input_weights = rng.uniform(
        low=-WEIGHT_SCALE,
        high=WEIGHT_SCALE,
        size=(HIDDEN, INPUTS),
    )

    # Bias da camada oculta: um bias para cada neuronio.
    hidden_bias = rng.uniform(
        low=-WEIGHT_SCALE,
        high=WEIGHT_SCALE,
        size=(HIDDEN,),
    )

    # Calcula a camada oculta em uma unica expressao matricial:
    #
    # X:             4 x 2
    # input_weights: 8 x 2
    # input_weights.T: 2 x 8
    # X @ input_weights.T: 4 x 8
    # hidden_bias: 8, somado por broadcasting em cada amostra
    hidden_matrix = relu(X @ input_weights.T + hidden_bias)

    # Calcula Beta por minimos quadrados regularizados:
    #
    # Beta = (H^T H + lambda I)^-1 H^T T
    #
    # Em codigo numerico, e melhor resolver A * Beta = B com np.linalg.solve
    # do que calcular explicitamente a inversa de A.
    regularized_left = hidden_matrix.T @ hidden_matrix
    regularized_left += RIDGE * np.eye(HIDDEN)

    right = hidden_matrix.T @ T
    output_weights = np.linalg.solve(regularized_left, right)

    return input_weights, hidden_bias, hidden_matrix, output_weights


def predict_float(hidden_matrix, output_weights):
    """Calcula a saida em ponto flutuante: Y = H * Beta."""
    return hidden_matrix @ output_weights


def quantize(values):
    """Converte valores float para inteiros Q8.8 com saturacao."""

    # Primeiro multiplica pela escala Q8.8.
    quantized = np.rint(values * SCALE)

    # Depois limita ao intervalo representavel por DATA_WIDTH com sinal.
    min_value = -(1 << (DATA_WIDTH - 1))
    max_value = (1 << (DATA_WIDTH - 1)) - 1
    quantized = np.clip(quantized, min_value, max_value)

    # int64 evita overflow nas multiplicacoes intermediarias do modelo fixo.
    return quantized.astype(np.int64)


def fixed_mul(left, right):
    """Multiplica dois numeros Q8.8 e retorna Q8.8."""
    return (left * right) >> FRAC_BITS


def predict_fixed(sample_q, input_weights_q, hidden_bias_q, output_weights_q):
    """Executa em Python o mesmo calculo inteiro feito pela IP."""

    # Camada oculta:
    # sample_q tem shape (2,)
    # input_weights_q tem shape (8, 2)
    # O broadcasting cria os produtos de cada entrada por cada neuronio.
    hidden_products = fixed_mul(input_weights_q, sample_q)
    hidden_acc = hidden_bias_q + np.sum(hidden_products, axis=1)

    # A IP usa ReLU na camada oculta.
    hidden_q = np.maximum(hidden_acc, 0)

    # Camada de saida:
    # output_weights_q tem shape (1, 8)
    # hidden_q tem shape (8,)
    output_products = fixed_mul(output_weights_q, hidden_q)
    output_q = np.sum(output_products, axis=1)

    # Satura a saida final para o mesmo intervalo de 16 bits.
    min_value = -(1 << (DATA_WIDTH - 1))
    max_value = (1 << (DATA_WIDTH - 1)) - 1
    output_q = np.clip(output_q, min_value, max_value)

    return hidden_q.astype(np.int64), output_q.astype(np.int64)


def verilog_number(value):
    """Formata um inteiro como literal Verilog assinado de 32 bits."""
    value = int(value)
    if value < 0:
        return f"-32'sd{abs(value)}"
    return f"32'sd{value}"


def write_register_files(sample_q, input_weights_q, hidden_bias_q, output_weights_q, expected_q):
    """Gera includes Verilog para carregar a IP e validar a saida."""

    lines = []

    def add_write(address, value, comment):
        # Comentarios ficam em portugues porque estes arquivos sao lidos junto
        # com o texto da dissertacao e com o testbench.
        lines.append(f"bus_write(16'h{address:04x}, {verilog_number(value)}); // {comment}")

    # Entradas da amostra 0.
    for feature in range(INPUTS):
        add_write(BASE_INPUT + feature, sample_q[feature], f"entrada[{feature}]")

    # Pesos da entrada para a camada oculta.
    address_offset = 0
    for neuron in range(HIDDEN):
        for feature in range(INPUTS):
            add_write(
                BASE_INPUT_WEIGHTS + address_offset,
                input_weights_q[neuron, feature],
                f"peso_entrada[{neuron}][{feature}]",
            )
            address_offset += 1

    # Biases da camada oculta.
    for neuron in range(HIDDEN):
        add_write(BASE_HIDDEN_BIAS + neuron, hidden_bias_q[neuron], f"bias_oculto[{neuron}]")

    # Pesos da camada oculta para a saida.
    address_offset = 0
    for output in range(OUTPUTS):
        for neuron in range(HIDDEN):
            add_write(
                BASE_OUTPUT_WEIGHTS + address_offset,
                output_weights_q[output, neuron],
                f"peso_saida[{output}][{neuron}]",
            )
            address_offset += 1

    # Pulso de inicio da inferencia.
    lines.append("bus_write(16'h0000, 32'h0000_0001); // inicio")
    REGISTER_WRITES_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Saida esperada para o testbench comparar automaticamente.
    expected = [
        f"localparam integer EXPECTED_OUTPUTS = {OUTPUTS};",
        f"localparam signed [31:0] EXPECTED_OUTPUT_0 = {verilog_number(expected_q[0])};",
    ]
    EXPECTED_OUTPUT_FILE.write_text("\n".join(expected) + "\n", encoding="utf-8")


def write_summary(float_predictions, fixed_predictions, labels_float, labels_fixed):
    """Registra um resumo simples para rastreabilidade."""

    mse_float = mean_squared_error(T.ravel(), float_predictions.ravel())
    acc_float = accuracy_score(labels_float, labels_float)
    acc_fixed = accuracy_score(labels_float, labels_fixed)

    rows = [
        "# ELM Reference Summary",
        "",
        "- Dataset: XOR",
        f"- Hidden neurons: `{HIDDEN}`",
        "- Activation: `ReLU`",
        f"- Seed: `{SEED}`",
        f"- Ridge: `{RIDGE}`",
        f"- Fixed-point format: `Q{DATA_WIDTH - FRAC_BITS}.{FRAC_BITS}`",
        f"- Float MSE: `{mse_float:.8f}`",
        f"- Float accuracy: `{acc_float:.4f}`",
        f"- Fixed accuracy: `{acc_fixed:.4f}`",
        "",
        "| sample | target | float_output | fixed_output_q | fixed_output | fixed_label |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for index in range(len(X)):
        fixed_as_float = fixed_predictions[index, 0] / float(SCALE)
        rows.append(
            f"| {index} | `{int(T[index, 0])}` | `{float_predictions[index, 0]:.6f}` | "
            f"`{int(fixed_predictions[index, 0])}` | `{fixed_as_float:.6f}` | "
            f"`{int(labels_fixed[index])}` |"
        )

    SUMMARY_FILE.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    """Executa o fluxo completo de referencia."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Treina o modelo ELM em ponto flutuante.
    input_weights, hidden_bias, hidden_matrix, output_weights = train_elm()

    # 2. Calcula predicoes float para medir o comportamento ideal.
    float_predictions = predict_float(hidden_matrix, output_weights)
    labels_float = (float_predictions.ravel() >= 0.5).astype(int)

    # 3. Quantiza os parametros que serao carregados na IP.
    input_weights_q = quantize(input_weights)
    hidden_bias_q = quantize(hidden_bias)

    # A IP armazena os pesos de saida em ordem OUTPUTS x HIDDEN.
    output_weights_q = quantize(output_weights.T)

    # 4. Executa a mesma inferencia em inteiro para todas as amostras XOR.
    fixed_predictions = []
    for sample in X:
        sample_q = quantize(sample)
        _, output_q = predict_fixed(sample_q, input_weights_q, hidden_bias_q, output_weights_q)
        fixed_predictions.append(output_q)
    fixed_predictions = np.vstack(fixed_predictions)
    labels_fixed = (fixed_predictions.ravel() >= (SCALE // 2)).astype(int)

    # 5. Gera arquivos para validar a amostra 0 no testbench Verilog.
    sample0_q = quantize(X[0])
    write_register_files(
        sample0_q,
        input_weights_q,
        hidden_bias_q,
        output_weights_q,
        fixed_predictions[0],
    )

    # 6. Gera resumo para rastreabilidade dos resultados.
    write_summary(float_predictions, fixed_predictions, labels_float, labels_fixed)

    # 7. Mostra no terminal uma saida curta e facil de conferir.
    print("ELM XOR reference generated")
    for index in range(len(X)):
        print(
            f"sample={index} "
            f"target={int(T[index, 0])} "
            f"output_q={int(fixed_predictions[index, 0])} "
            f"label={int(labels_fixed[index])}"
        )


if __name__ == "__main__":
    main()
