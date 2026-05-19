#!/usr/bin/env python3

import argparse
import csv
import json
import random
from pathlib import Path


BASE_INPUT = 0x0100
BASE_INPUT_WEIGHTS = 0x1000
BASE_HIDDEN_BIAS = 0x2000
BASE_OUTPUT_WEIGHTS = 0x3000
BASE_OUTPUT = 0x4000
ADDR_CONTROL = 0x0000


def read_dataset(path, label_column):
    with open(path, "r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    if not rows:
        raise ValueError("dataset is empty")

    if label_column not in reader.fieldnames:
        raise ValueError(f"label column '{label_column}' was not found")

    feature_columns = [name for name in reader.fieldnames if name != label_column]
    features = [[float(row[name]) for name in feature_columns] for row in rows]
    labels = [row[label_column] for row in rows]
    return feature_columns, features, labels


def build_targets(labels, task):
    if task == "regression":
        return [[float(label)] for label in labels], None

    class_names = sorted(set(labels), key=lambda item: (not is_number(item), item))
    class_index = {name: index for index, name in enumerate(class_names)}

    if len(class_names) == 2:
        targets = [[float(class_index[label])] for label in labels]
    else:
        targets = []
        for label in labels:
            row = [0.0] * len(class_names)
            row[class_index[label]] = 1.0
            targets.append(row)

    return targets, class_names


def is_number(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def transpose(matrix):
    return [list(row) for row in zip(*matrix)]


def matmul(left, right):
    rows = len(left)
    shared = len(right)
    cols = len(right[0])
    result = [[0.0 for _ in range(cols)] for _ in range(rows)]

    for row in range(rows):
        for col in range(cols):
            acc = 0.0
            for idx in range(shared):
                acc += left[row][idx] * right[idx][col]
            result[row][col] = acc

    return result


def identity(size):
    return [[1.0 if row == col else 0.0 for col in range(size)] for row in range(size)]


def add_ridge(matrix, ridge):
    result = [row[:] for row in matrix]
    for idx in range(len(result)):
        result[idx][idx] += ridge
    return result


def invert_matrix(matrix):
    size = len(matrix)
    augmented = [matrix[row][:] + identity(size)[row] for row in range(size)]

    for col in range(size):
        pivot_row = max(range(col, size), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot_row][col]) < 1e-12:
            raise ValueError("matrix is singular; increase --ridge")

        if pivot_row != col:
            augmented[col], augmented[pivot_row] = augmented[pivot_row], augmented[col]

        pivot = augmented[col][col]
        augmented[col] = [value / pivot for value in augmented[col]]

        for row in range(size):
            if row == col:
                continue
            factor = augmented[row][col]
            augmented[row] = [
                augmented[row][idx] - factor * augmented[col][idx]
                for idx in range(2 * size)
            ]

    return [row[size:] for row in augmented]


def activate(value, activation):
    if activation == "linear":
        return value
    if activation == "relu":
        return max(0.0, value)
    if activation == "hard_sigmoid":
        return min(1.0, max(0.0, 0.25 * value + 0.5))
    raise ValueError(f"unsupported activation '{activation}'")


def build_hidden_matrix(features, input_weights, hidden_bias, activation):
    hidden_matrix = []
    for sample in features:
        hidden_row = []
        for hidden_idx, weights in enumerate(input_weights):
            acc = hidden_bias[hidden_idx]
            for feature_idx, feature_value in enumerate(sample):
                acc += feature_value * weights[feature_idx]
            hidden_row.append(activate(acc, activation))
        hidden_matrix.append(hidden_row)
    return hidden_matrix


def fit_output_weights(hidden_matrix, targets, ridge):
    sample_count = len(hidden_matrix)
    hidden_count = len(hidden_matrix[0])
    hidden_t = transpose(hidden_matrix)

    if sample_count >= hidden_count:
        lhs = add_ridge(matmul(hidden_t, hidden_matrix), ridge)
        rhs = matmul(hidden_t, targets)
        return matmul(invert_matrix(lhs), rhs)

    lhs = add_ridge(matmul(hidden_matrix, hidden_t), ridge)
    dual = matmul(invert_matrix(lhs), targets)
    return matmul(hidden_t, dual)


def predict_float(features, input_weights, hidden_bias, output_weights, activation):
    hidden_matrix = build_hidden_matrix(features, input_weights, hidden_bias, activation)
    return matmul(hidden_matrix, output_weights)


def classify_output(output_row, class_names):
    if class_names is None:
        return output_row[0]

    if len(class_names) == 2:
        return class_names[1] if output_row[0] >= 0.5 else class_names[0]

    best_index = max(range(len(output_row)), key=lambda index: output_row[index])
    return class_names[best_index]


def mse(predictions, targets):
    error_sum = 0.0
    count = 0
    for pred_row, target_row in zip(predictions, targets):
        for pred, target in zip(pred_row, target_row):
            error = pred - target
            error_sum += error * error
            count += 1
    return error_sum / count


def accuracy(predictions, labels, class_names):
    if class_names is None:
        return None
    correct = 0
    for pred_row, label in zip(predictions, labels):
        if classify_output(pred_row, class_names) == label:
            correct += 1
    return correct / len(labels)


def quantize_value(value, data_width, frac_bits):
    scale = 1 << frac_bits
    quantized = int(round(value * scale))
    return saturate_int(quantized, data_width)


def saturate_int(value, data_width):
    min_value = -(1 << (data_width - 1))
    max_value = (1 << (data_width - 1)) - 1
    return max(min_value, min(max_value, int(value)))


def fixed_mul(left, right, frac_bits):
    return (left * right) >> frac_bits


def activate_fixed(value, activation, data_width, frac_bits):
    if activation == "linear":
        return saturate_int(value, data_width)
    if activation == "relu":
        if value < 0:
            return 0
        return saturate_int(value, data_width)
    if activation == "hard_sigmoid":
        hard_sigmoid = (value >> 2) + (1 << (frac_bits - 1))
        one = 1 << frac_bits
        if hard_sigmoid < 0:
            return 0
        if hard_sigmoid > one:
            return one
        return saturate_int(hard_sigmoid, data_width)
    raise ValueError(f"unsupported activation '{activation}'")


def predict_fixed(input_q, input_weights_q, hidden_bias_q, output_weights_q,
                  activation, data_width, frac_bits):
    hidden_values = []
    for hidden_idx, weights in enumerate(input_weights_q):
        acc = hidden_bias_q[hidden_idx]
        for feature_idx, feature_value in enumerate(input_q):
            acc += fixed_mul(feature_value, weights[feature_idx], frac_bits)
        hidden_values.append(activate_fixed(acc, activation, data_width, frac_bits))

    outputs = []
    for output_idx, weights in enumerate(output_weights_q):
        acc = 0
        for hidden_idx, hidden_value in enumerate(hidden_values):
            acc += fixed_mul(hidden_value, weights[hidden_idx], frac_bits)
        outputs.append(saturate_int(acc, data_width))

    return hidden_values, outputs


def activation_code(activation):
    return {
        "linear": 0,
        "relu": 1,
        "hard_sigmoid": 2,
    }[activation]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_register_files(output_dir, sample, input_weights_q, hidden_bias_q, output_weights_q):
    verilog_lines = []
    text_lines = []

    def verilog_signed_literal(value):
        if value < 0:
            return f"-32'sd{abs(value)}"
        return f"32'sd{value}"

    def add_write(addr, value, comment):
        verilog_lines.append(
            f"bus_write(16'h{addr:04x}, {verilog_signed_literal(value)}); // {comment}"
        )
        text_lines.append(f"0x{addr:04x} {value} # {comment}")

    for idx, value in enumerate(sample["input_q"]):
        add_write(BASE_INPUT + idx, value, f"entrada[{idx}]")

    flat_idx = 0
    for hidden_idx, row in enumerate(input_weights_q):
        for feature_idx, value in enumerate(row):
            add_write(BASE_INPUT_WEIGHTS + flat_idx, value,
                      f"peso_entrada[{hidden_idx}][{feature_idx}]")
            flat_idx += 1

    for hidden_idx, value in enumerate(hidden_bias_q):
        add_write(BASE_HIDDEN_BIAS + hidden_idx, value, f"bias_oculto[{hidden_idx}]")

    flat_idx = 0
    for output_idx, row in enumerate(output_weights_q):
        for hidden_idx, value in enumerate(row):
            add_write(BASE_OUTPUT_WEIGHTS + flat_idx, value,
                      f"peso_saida[{output_idx}][{hidden_idx}]")
            flat_idx += 1

    verilog_lines.append("bus_write(16'h0000, 32'h0000_0001); // inicio")
    text_lines.append("0x0000 1 # inicio")

    (output_dir / "register_writes_sample0.vh").write_text(
        "\n".join(verilog_lines) + "\n",
        encoding="utf-8",
    )
    (output_dir / "register_writes_sample0.txt").write_text(
        "\n".join(text_lines) + "\n",
        encoding="utf-8",
    )

    expected_lines = [
        f"localparam integer EXPECTED_OUTPUTS = {len(sample['output_q'])};"
    ]
    for output_idx, value in enumerate(sample["output_q"]):
        expected_lines.append(
            f"localparam signed [31:0] EXPECTED_OUTPUT_{output_idx} = "
            f"{verilog_signed_literal(value)};"
        )

    (output_dir / "expected_sample0.vh").write_text(
        "\n".join(expected_lines) + "\n",
        encoding="utf-8",
    )


def write_summary(output_dir, args, feature_columns, class_names, train_mse,
                  train_accuracy, quantized_samples):
    lines = [
        "# ELM Reference Summary",
        "",
        f"- Dataset: `{args.dataset}`",
        f"- Features: {', '.join(feature_columns)}",
        f"- Task: `{args.task}`",
        f"- Hidden neurons: `{args.hidden}`",
        f"- Activation: `{args.activation}`",
        f"- Seed: `{args.seed}`",
        f"- Ridge: `{args.ridge}`",
        f"- Fixed-point format: `Q{args.data_width - args.frac_bits}.{args.frac_bits}`",
        f"- Float train MSE: `{train_mse:.8f}`",
    ]

    if train_accuracy is not None:
        lines.append(f"- Float train accuracy: `{train_accuracy:.4f}`")
    if class_names is not None:
        lines.append(f"- Classes: `{', '.join(class_names)}`")

    lines.extend([
        "",
        "## Quantized Samples",
        "",
        "| sample | input_q | output_q | output_float |",
        "| --- | --- | --- | --- |",
    ])

    for sample in quantized_samples:
        lines.append(
            f"| {sample['index']} | `{sample['input_q']}` | "
            f"`{sample['output_q']}` | `{sample['output_from_q']}` |"
        )

    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an ELM reference model and export fixed-point IP parameters."
    )
    parser.add_argument("--dataset", default="examples/xor.csv")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--activation", choices=["linear", "relu", "hard_sigmoid"], default="relu")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--weight-scale", type=float, default=1.0)
    parser.add_argument("--data-width", type=int, default=16)
    parser.add_argument("--frac-bits", type=int, default=8)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output-dir", default="build/elm_reference/xor_q8_8")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_columns, features, labels = read_dataset(args.dataset, args.label_column)
    targets, class_names = build_targets(labels, args.task)

    rng = random.Random(args.seed)
    input_weights = [
        [rng.uniform(-args.weight_scale, args.weight_scale) for _ in feature_columns]
        for _ in range(args.hidden)
    ]
    hidden_bias = [rng.uniform(-args.weight_scale, args.weight_scale) for _ in range(args.hidden)]

    hidden_matrix = build_hidden_matrix(features, input_weights, hidden_bias, args.activation)
    output_weights = fit_output_weights(hidden_matrix, targets, args.ridge)
    predictions = predict_float(features, input_weights, hidden_bias, output_weights, args.activation)

    train_mse = mse(predictions, targets)
    train_accuracy = accuracy(predictions, labels, class_names)

    input_weights_q = [
        [quantize_value(value, args.data_width, args.frac_bits) for value in row]
        for row in input_weights
    ]
    hidden_bias_q = [
        quantize_value(value, args.data_width, args.frac_bits)
        for value in hidden_bias
    ]
    output_weights_output_major = [
        [output_weights[hidden_idx][output_idx] for hidden_idx in range(args.hidden)]
        for output_idx in range(len(output_weights[0]))
    ]
    output_weights_q = [
        [quantize_value(value, args.data_width, args.frac_bits) for value in row]
        for row in output_weights_output_major
    ]

    quantized_samples = []
    for sample_idx, feature_row in enumerate(features):
        input_q = [quantize_value(value, args.data_width, args.frac_bits) for value in feature_row]
        hidden_q, output_q = predict_fixed(
            input_q,
            input_weights_q,
            hidden_bias_q,
            output_weights_q,
            args.activation,
            args.data_width,
            args.frac_bits,
        )
        quantized_samples.append({
            "index": sample_idx,
            "input": feature_row,
            "input_q": input_q,
            "hidden_q": hidden_q,
            "output_q": output_q,
            "output_from_q": [value / float(1 << args.frac_bits) for value in output_q],
            "float_prediction": predictions[sample_idx],
            "target": targets[sample_idx],
            "label": labels[sample_idx],
        })

    sample = quantized_samples[args.sample_index]

    float_payload = {
        "activation": args.activation,
        "class_names": class_names,
        "feature_columns": feature_columns,
        "hidden_bias": hidden_bias,
        "input_weights_hidden_major": input_weights,
        "output_weights_hidden_by_output": output_weights,
        "ridge": args.ridge,
        "seed": args.seed,
        "task": args.task,
        "train_accuracy": train_accuracy,
        "train_mse": train_mse,
    }
    write_json(output_dir / "model_float.json", float_payload)

    fixed_payload = {
        "activation": args.activation,
        "activation_code": activation_code(args.activation),
        "class_names": class_names,
        "data_width": args.data_width,
        "feature_columns": feature_columns,
        "frac_bits": args.frac_bits,
        "format": f"Q{args.data_width - args.frac_bits}.{args.frac_bits}",
        "hidden": args.hidden,
        "hidden_bias": hidden_bias_q,
        "inputs": len(feature_columns),
        "input_weights_hidden_major": input_weights_q,
        "outputs": len(output_weights_q),
        "output_weights_output_major": output_weights_q,
        "register_map": {
            "control": ADDR_CONTROL,
            "input_base": BASE_INPUT,
            "input_weights_base": BASE_INPUT_WEIGHTS,
            "hidden_bias_base": BASE_HIDDEN_BIAS,
            "output_weights_base": BASE_OUTPUT_WEIGHTS,
            "output_base": BASE_OUTPUT,
        },
        "samples": quantized_samples,
    }
    write_json(output_dir / "model_q8_8.json", fixed_payload)
    write_register_files(output_dir, sample, input_weights_q, hidden_bias_q, output_weights_q)
    write_summary(
        output_dir,
        args,
        feature_columns,
        class_names,
        train_mse,
        train_accuracy,
        quantized_samples,
    )

    if args.print_summary:
        print(f"output_dir={output_dir}")
        print(f"train_mse={train_mse:.8f}")
        if train_accuracy is not None:
            print(f"train_accuracy={train_accuracy:.4f}")
        print(f"sample{args.sample_index}_output_q={sample['output_q']}")
        print(f"sample{args.sample_index}_output_float={sample['output_from_q']}")


if __name__ == "__main__":
    main()
