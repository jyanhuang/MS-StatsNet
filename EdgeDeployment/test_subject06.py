# -*- coding: utf-8 -*-
"""Evaluate best_model.onnx on the held-out subject-06 MATLAB data."""
import argparse
from pathlib import Path
import time

import numpy as np
import scipy.io as sio


HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "best_model.onnx"
DEFAULT_DATA = HERE.parent / "subject_06.mat"


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def load_data(path):
    mat = sio.loadmat(str(path))
    if "EEGsample" not in mat or "substate" not in mat:
        raise KeyError("MAT 文件必须包含 EEGsample 和 substate")
    eeg = np.asarray(mat["EEGsample"])
    labels = np.asarray(mat["substate"]).squeeze().astype(np.int64)
    if eeg.ndim != 3 or eeg.shape[1:] != (30, 384):
        raise ValueError(f"期望 EEGsample 形状 [N,30,384]，实际为 {eeg.shape}")
    if len(eeg) != len(labels):
        raise ValueError("EEGsample 与 substate 样本数不一致")

    # Exactly matches main_imp.py: keep labels 0/1, then per-channel temporal z-score.
    keep = (labels == 0) | (labels == 1)
    x = eeg[keep].astype(np.float32)[:, None, :, :]
    y = labels[keep]
    mean = np.mean(x, axis=3, keepdims=True)
    std = np.std(x, axis=3, keepdims=True)
    x = ((x - mean) / (std + 1e-8)).astype(np.float32)
    return np.ascontiguousarray(x), y


def metrics(y, pred):
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    specificity = tn / (tn + fp + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    return {
        "acc": float(np.mean(pred == y)), "pre": precision, "recall": recall,
        "f1": f1, "spec": specificity, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--threshold", type=float, default=0.540)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold 必须在 [0,1] 内")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size 和 --threads 必须大于 0")

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit("请安装依赖: python -m pip install onnxruntime scipy numpy") from exc

    x, y = load_data(args.data)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(args.model), sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    outputs = []
    start = time.perf_counter()
    for pos in range(0, len(x), args.batch_size):
        outputs.append(session.run([output_name], {input_name: x[pos:pos + args.batch_size]})[0])
    elapsed = time.perf_counter() - start
    logits = np.concatenate(outputs)
    probs = softmax(logits)[:, 1]
    pred = (probs >= args.threshold).astype(np.int64)
    result = metrics(y, pred)

    print(f"model={args.model}")
    print(f"data={args.data}")
    print(f"samples={len(y)}, threshold={args.threshold:.3f}")
    print(
        f"acc={result['acc']:.4f}, pre={result['pre']:.4f}, "
        f"recall={result['recall']:.4f}, f1={result['f1']:.4f}, "
        f"spec={result['spec']:.4f}"
    )
    print(f"TP={result['TP']}, TN={result['TN']}, FP={result['FP']}, FN={result['FN']}")
    print(f"整批推理={elapsed * 1000:.2f} ms, 平均={elapsed * 1000 / len(y):.3f} ms/sample")
    print("训练日志期望: acc=0.9578, pre=0.9318, recall=0.9880, f1=0.9591, spec=0.9277")


if __name__ == "__main__":
    main()
