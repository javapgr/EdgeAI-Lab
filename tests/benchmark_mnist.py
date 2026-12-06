"""Compare the same 100 MNIST samples through one INT8 interpreter."""

import argparse
import csv
import runpy
from statistics import median
from time import perf_counter

from qa_common import APP, INT8, INT8_HASH, OUT, ROOT, sha, write_csv, write_json

import cv2
import numpy as np
import tensorflow as tf

DATASET_HASH = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def direct(recognizer, pixels):
    scale, zero = recognizer.entrada["quantization"]
    normalized = pixels.astype(np.float32) / 255
    tensor = np.clip(np.rint(normalized / scale + zero), -128, 127).astype(np.int8)
    interpreter = recognizer.interprete
    start = perf_counter()
    interpreter.set_tensor(recognizer.entrada["index"], tensor[None, :, :, None])
    interpreter.invoke()
    raw = interpreter.get_tensor(recognizer.salida["index"])[0]
    ms = 1000 * (perf_counter() - start)
    scale, zero = recognizer.salida["quantization"]
    scores = (raw.astype(np.float32) - zero) * scale
    prediction = int(scores.argmax())
    return prediction, float(scores[prediction]), ms


def desktop_image(pixels, light, resize, margin):
    large = cv2.resize(pixels, None, fx=resize, fy=resize, interpolation=cv2.INTER_NEAREST)
    framed = np.pad(large, margin)
    return cv2.cvtColor(255 - framed if light else framed, cv2.COLOR_GRAY2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default="data/mnist.npz", help="Local canonical Keras MNIST NPZ")
    parser.add_argument("--resize", type=int, default=4)
    parser.add_argument("--margin", type=int, default=16)
    args = parser.parse_args()
    if args.resize < 1 or args.margin < 0:
        parser.error("resize must be positive and margin nonnegative")
    dataset = ROOT / args.dataset
    if not dataset.is_file():
        parser.error(f"MNIST local ausente: {dataset}. Se requiere autorización para descargarlo.")
    assert sha(dataset) == DATASET_HASH
    assert sha(INT8) == INT8_HASH
    with np.load(dataset, allow_pickle=False) as archive:
        pixels, labels = archive["x_test"], archive["y_test"]
    assert pixels.shape == (10000, 28, 28) and pixels.dtype == np.uint8
    assert labels.shape == (10000,)
    with (ROOT / "results/desktop-mnist/inferencia.csv").open(encoding="utf-8", newline="") as stream:
        historical = list(csv.DictReader(stream))
    assert len(historical) == 100
    recognizer = runpy.run_path(str(APP))["Reconocedor"](INT8)
    direct(recognizer, pixels[0])
    recognizer.predecir(desktop_image(pixels[0], True, args.resize, args.margin))
    matrix_a = np.zeros((10, 10), dtype=int)
    matrix_b = np.zeros_like(matrix_a)
    rows = []
    for index, old in enumerate(historical):
        original, label = pixels[index], int(labels[index])
        assert int(old["indice_mnist_test"]) == index and int(old["esperado"]) == label
        polarity = old["fondo"]
        assert polarity in {"claro", "oscuro"}
        enlarged = desktop_image(original, polarity == "claro", args.resize, args.margin)
        a, score_a, ms_a = direct(recognizer, original)
        processed, b, score_b, ms_b = recognizer.predecir(enlarged)
        matrix_a[label, a] += 1
        matrix_b[label, b] += 1
        failed = a != label or b != label
        evidence = f"mnist_failures/{index:03d}" if failed else ""
        if failed:
            folder = OUT / evidence
            folder.mkdir(parents=True, exist_ok=True)
            for name, image in (("original", original), ("desktop_input", enlarged), ("desktop_28x28", processed)):
                if not cv2.imwrite(str(folder / f"{name}.png"), image):
                    raise OSError(f"No se pudo guardar {folder / name}")
        rows.append(dict(index=index, label=label, direct_prediction=a, desktop_prediction=b,
                         direct_confidence=score_a, desktop_confidence=score_b, direct_ms=ms_a,
                         desktop_ms=ms_b, polarity=polarity, direct_correct=int(a == label),
                         desktop_correct=int(b == label), regression=int(a == label and b != label),
                         recovery=int(a != label and b == label), historical_prediction=int(old["prediccion"]),
                         evidence=evidence))
    write_csv("mnist_paired.csv", rows)
    for name, matrix in (("direct", matrix_a), ("desktop", matrix_b)):
        write_csv(f"mnist_confusion_{name}.csv",
                  [{"true_label": i, **{f"pred_{j}": int(matrix[i, j]) for j in range(10)}} for i in range(10)])
    summary = dict(
        samples=len(rows), dataset_sha256=sha(dataset), model_sha256=sha(INT8), threads=1,
        tensorflow=tf.__version__, opencv=cv2.__version__, resize_factor=args.resize, margin_px=args.margin,
        interpolation="INTER_NEAREST", polarity_source="results/desktop-mnist/inferencia.csv",
        historical_exact_parameters_known=False,
        latency_scope="set_tensor + invoke + get_tensor, after warm-up, excluding preprocessing",
        median_direct_ms=median(r["direct_ms"] for r in rows), median_desktop_ms=median(r["desktop_ms"] for r in rows),
        direct_correct=int(matrix_a.trace()), desktop_correct=int(matrix_b.trace()),
        regression_indices=[r["index"] for r in rows if r["regression"]],
        recovery_indices=[r["index"] for r in rows if r["recovery"]],
        historical_disagreement_indices=[r["index"] for r in rows if r["desktop_prediction"] != r["historical_prediction"]],
        by_class=[dict(label=i, samples=int(matrix_a[i].sum()), direct_correct=int(matrix_a[i, i]),
                       desktop_correct=int(matrix_b[i, i]), regressions=sum(r["regression"] for r in rows if r["label"] == i))
                  for i in range(10)],
        by_polarity={p: {k: sum(r[k] for r in rows if r["polarity"] == p)
                        for k in ("direct_correct", "desktop_correct", "regression", "recovery")}
                     for p in ("claro", "oscuro")},
        digit_9=[r for r in rows if r["label"] == 9],
    )
    write_json("mnist_summary.json", summary)
    print(f"Directo {summary['direct_correct']}/100, escritorio {summary['desktop_correct']}/100")


if __name__ == "__main__":
    main()
