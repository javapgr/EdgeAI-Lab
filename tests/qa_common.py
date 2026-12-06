"""Shared paths and artifact helpers for functional validation."""

import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / os.environ.get("EDGE_QA_OUTPUT", ".venv/qa-results")
APP = ROOT / "app/S16_HT04_App_Escritorio_Digitos.py"
NOTEBOOK = ROOT / "notebooks/S16_HT04_Herramientas_IA.ipynb"
INT8 = ROOT / "models/mnist_int8.tflite"
TINY = ROOT / "models/gestos.tflite"
INT8_HASH = "db03e1622b920fe0aa9af6ed0dcb4073f53df0c4c3fab37f6b564a8cd4cf070b"
TINY_HASH = "f0729891b73cd293f2f6c0ad03e116f894f477e5dd15a828a351c50cb12d8845"
os.environ.setdefault("KERAS_HOME", str(ROOT / ".venv/keras-config"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib-config"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cells():
    return ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]]


def write_json(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
