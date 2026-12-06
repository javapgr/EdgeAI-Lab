"""Execute the notebook's OpenCV operations on local versioned inputs."""

import argparse
import ast
import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from qa_common import ROOT, cells, sha, write_json

import cv2
import numpy as np


def notebook_invalid_inputs(notebook):
    scope = {"cv2": cv2, "np": np}
    for index, names in ((15, {"subir_imagen", "decodificar_imagen"}),
                         (27, {"preprocesar", "clasificar"})):
        functions = [n for n in ast.parse(notebook[index]).body
                     if isinstance(n, ast.FunctionDef) and n.name in names]
        assert len(functions) == len(names)
        exec(compile(ast.Module(body=functions, type_ignores=[]), f"notebook cell {index}", "exec"), scope)

    def rejects(function, *args):
        try:
            function(*args)
        except ValueError as error:
            return str(error)
        raise AssertionError("La entrada inválida fue aceptada")

    mock_colab = ModuleType("google.colab")
    mock_colab.files = SimpleNamespace(upload=lambda: {})
    with patch.dict(sys.modules, {"google.colab": mock_colab}):
        cancelled = rejects(scope["subir_imagen"])
        mock_colab.files.upload = lambda: {"invalid.jpg": b"not an image"}
        corrupt = rejects(scope["subir_imagen"])
        mock_colab.files.upload = lambda: {"empty.jpg": b""}
        empty = rejects(scope["subir_imagen"])
    blank = rejects(scope["clasificar"], np.full((80, 80, 3), 255, np.uint8))
    empty_roi = rejects(scope["clasificar"], np.zeros((0, 0, 3), np.uint8))
    return dict(cancelled_upload=cancelled, corrupt_upload=corrupt, empty_upload=empty,
                blank_digit=blank, empty_roi=empty_roi)


HAAR_PROBE = """
import hashlib
import json
from pathlib import Path
import sys

site, face, code = sys.argv[1:]
if site:
    sys.path.insert(0, site)
import cv2

if site and not Path(cv2.__file__).resolve().is_relative_to(Path(site).resolve()):
    print(json.dumps({"status": "BLOCKED", "reason": "isolated cv2 target unavailable"}))
    raise SystemExit(0)
import os
scope = {"cv2": cv2, "os": os}
exec(code, scope)
try:
    detector = scope["cargar_detector_haar"]()
except ValueError as error:
    print(json.dumps({"status": "UNAVAILABLE", "reason": str(error), "opencv": cv2.__version__}))
    raise SystemExit(0)
photo = cv2.imread(face)
assert photo is not None
gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
faces = [list(map(int, rect)) for rect in
         detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))]
class EmptyClassifier:
    def __init__(self, _):
        pass
    def empty(self):
        return True
cv2.CascadeClassifier = EmptyClassifier
try:
    scope["cargar_detector_haar"]()
except ValueError as error:
    invalid_result = str(error).replace(cv2.data.haarcascades, "")
else:
    raise AssertionError("Se aceptó un clasificador vacío")
cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
print(json.dumps({"status": "PASS" if faces else "FAIL", "opencv": cv2.__version__,
                  "face_shape": list(photo.shape), "faces": faces,
                  "haar_xml_sha256": hashlib.sha256(cascade.read_bytes()).hexdigest(),
                  "invalid_classifier": invalid_result}))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--face", default="results/ho08_opencv/deteccion_facial_nasa.png",
                        help="Local sample for Haar; default uses the published annotated figure")
    parser.add_argument("--haar-site", help="Optional isolated OpenCV Contrib target directory")
    args = parser.parse_args()
    notebook = cells()
    sample = ROOT / "data/samples"
    fruits = sample / "fruits.jpg"
    smarties = sample / "smarties.png"
    face = ROOT / args.face

    for path in (fruits, smarties, face):
        assert path.is_file(), path
    scope = {"cv2": cv2, "np": np, "leer_muestra": lambda name: cv2.imread(str(sample / name))}
    for index, marker in ((5, "\nmostrar"), (7, "\nfig,"),
                                    (9, "\nfig,"), (11, "\nres ="),
                                    (13, "\nfig,")):
        code = notebook[index].split(marker, 1)[0]
        exec(compile(code, f"notebook cell {index}", "exec"), scope)

    detector_function = next(n for n in ast.parse(notebook[15]).body
                             if isinstance(n, ast.FunctionDef) and n.name == "cargar_detector_haar")
    haar_code = ast.unparse(detector_function)

    def haar(site):
        result = subprocess.check_output([sys.executable, "-I", "-B", "-X", "utf8", "-c", HAAR_PROBE,
                                          site, str(face), haar_code], encoding="utf-8")
        return json.loads(result)

    base_haar = haar("")
    optional_haar = haar(str(ROOT / args.haar_site)) if args.haar_site else None
    if args.haar_site:
        assert optional_haar["status"] == "PASS", optional_haar
    assert base_haar["status"] in {"PASS", "UNAVAILABLE"}, base_haar
    assert scope["img"].shape == (480, 512, 3) and scope["dulces"].shape == (356, 413, 3)
    expected_shapes = {"gris": (480, 512), "hsv": (480, 512, 3), "peque": (224, 224, 3),
                       "recorte": (250, 250, 3), "rotada": (480, 512, 3), "suave": (480, 512),
                       "binaria": (480, 512), "bordes": (480, 512)}
    for name, shape in expected_shapes.items():
        assert scope[name].shape == shape
    observed = dict(
        fruits_shape=list(scope["img"].shape), smarties_shape=list(scope["dulces"].shape),
        dtype=str(scope["img"].dtype), center_bgr=scope["img"][240, 256].tolist(),
        notebook_pixel_100_200_bgr=scope["img"][100, 200].tolist(),
        shapes={name: list(scope[name].shape) for name in expected_shapes}, rotation_degrees=30,
        rotation_matrix=scope["M"].tolist(), blur_kernel=[7, 7], blur_changed=bool(np.any(scope["suave"] != scope["gris"])),
        otsu=float(scope["umbral_otsu"]), canny_thresholds=[50, 150], canny_pixels=int(cv2.countNonZero(scope["bordes"])),
        contours_after_opening=len(scope["cont"]), objects=len(scope["centros"]), green_objects=len(scope["verdes"]),
        green_mask_pixels=int(cv2.countNonZero(scope["mask_v"])), face_sample=args.face,
    )
    write_json("opencv_validation.json", dict(
        opencv=cv2.__version__, observed=observed,
        sha256={"fruits": sha(fruits), "smarties": sha(smarties), "face": sha(face)},
        historical={"roi_height_width": [240, 256], "otsu": 81, "canny_pixels": 4801, "contours_after_opening": 13,
                    "objects": 14, "green_objects": 3, "green_mask_pixels": 5362, "nasa_faces": 1},
        haar_base=base_haar, haar_isolated=optional_haar,
        haar_scope="local input; default is an annotated historical figure",
        notebook_invalid_inputs=notebook_invalid_inputs(notebook)))
    print(observed)


if __name__ == "__main__":
    main()
