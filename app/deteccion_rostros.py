"""Prueba local de detección facial Haar con la cámara predeterminada."""

import os
from pathlib import Path
import sys


def main():
    # La detección Haar en una sola cámara no necesita un grupo de hilos BLAS.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    # El entorno de QA conserva Contrib separado del OpenCV base.
    contrib = Path(sys.prefix) / "qa-haar"
    if (contrib / "cv2").is_dir():
        sys.path.insert(0, str(contrib))

    try:
        import cv2
    except (ImportError, OSError) as error:
        print(f"No se pudo cargar OpenCV: {error}", file=sys.stderr)
        return 1
    cv2.setNumThreads(1)

    clasificador = getattr(cv2, "CascadeClassifier", None)
    if clasificador is None:
        clasificador = getattr(getattr(cv2, "xobjdetect", None), "CascadeClassifier", None)
    if clasificador is None:
        print("Este OpenCV no incluye Haar. Usa el perfil Contrib de requirements.txt.", file=sys.stderr)
        return 1

    directorio = getattr(getattr(cv2, "data", None), "haarcascades", "")
    xml = Path(directorio) / "haarcascade_frontalface_default.xml"
    try:
        if not xml.is_file():
            raise FileNotFoundError(f"No se encontró {xml.name}.")
        detector = clasificador(str(xml))
        if detector.empty():
            raise ValueError(f"El clasificador {xml.name} está vacío.")
    except (OSError, ValueError, cv2.error) as error:
        print(f"No se pudo cargar Haar: {error}", file=sys.stderr)
        return 1

    camara = None
    ventana_abierta = False
    try:
        camara = cv2.VideoCapture(0)
        if not camara.isOpened():
            raise OSError("No se pudo abrir la cámara. Comprueba los permisos y si otra aplicación la está usando.")
        while True:
            ok, imagen = camara.read()
            if not ok or imagen is None or imagen.size == 0:
                raise OSError("La cámara no devolvió un fotograma válido.")
            gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
            rostros = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            for x, y, ancho, alto in rostros:
                cv2.rectangle(imagen, (x, y), (x + ancho, y + alto), (0, 255, 0), 2)
            cv2.putText(imagen, f"Rostros: {len(rostros)}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Deteccion facial | Q o ESC para salir", imagen)
            ventana_abierta = True
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                return 0
    except (OSError, cv2.error) as error:
        print(f"Error de cámara o visualización: {error}", file=sys.stderr)
        return 1
    finally:
        if camara is not None:
            camara.release()
        if ventana_abierta:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
