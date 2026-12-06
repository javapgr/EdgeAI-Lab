"""Exercise the real Tkinter controller with local fixtures and a camera double."""

import runpy
import tempfile
import tkinter as tk
from pathlib import Path
from unittest.mock import patch

from qa_common import APP, INT8, OUT, write_json

import cv2
import numpy as np


class CameraDouble:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.releases = 0

    def isOpened(self):
        return True

    def read(self):
        return next(self.frames)

    def release(self):
        self.releases += 1


def main():
    module = runpy.run_path(str(APP))
    gui = module["Aplicacion"]
    root = tk.Tk()
    root.withdraw()
    controller = gui(root, module["Reconocedor"](INT8))
    root.update_idletasks()
    evidence = OUT / "desktop_exports"
    evidence.mkdir(parents=True, exist_ok=True)
    outcome = {"tk_patchlevel": root.tk.call("info", "patchlevel"),
               "camera_scope": "double only", "inference": {}, "export": {}, "resources": {}}
    light = np.full((120, 120, 3), 255, np.uint8)
    cv2.line(light, (60, 25), (60, 95), (0, 0, 0), 8)
    low = np.full_like(light, 127)
    cv2.line(low, (60, 25), (60, 95), (122, 122, 122), 8)

    def save_fixture(path, image):
        ok, binary = cv2.imencode(".png", image)
        assert ok
        path.write_bytes(binary.tobytes())

    def verify_export(path):
        image = module["leer_imagen"](path)
        assert image.size and path.stat().st_size
        return {"path": path.relative_to(OUT).as_posix(), "shape": list(image.shape), "bytes": path.stat().st_size}

    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        def fixture_message():
            return controller.estado.get().replace(repr(directory)[1:-1], "<fixture>").replace(directory, "<fixture>")

        fixture_dir = Path(directory) / "ruta con espacios y ñ"
        fixture_dir.mkdir()
        cases = {
            "valid": (Path(directory) / "valid.png", light, True),
            "light_background": (fixture_dir / "dígito claro.png", light, True),
            "dark_background": (fixture_dir / "dígito oscuro.png", 255 - light, True),
            "missing": (fixture_dir / "missing.png", None, False),
            "empty": (fixture_dir / "empty.png", b"", False),
            "corrupt": (fixture_dir / "corrupt.png", b"not a PNG", False),
            "white": (fixture_dir / "white.png", np.full_like(light, 255), False),
            "black": (fixture_dir / "black.png", np.zeros_like(light), False),
            "low_contrast": (fixture_dir / "low.png", low, False),
        }
        for name, (path, content, valid) in cases.items():
            if isinstance(content, np.ndarray):
                save_fixture(path, content)
            elif isinstance(content, bytes):
                path.write_bytes(content)
            if valid:
                destination = evidence / f"{name}.jpg"
            else:
                destination = fixture_dir / f"{name}_unexpected.jpg"
            with patch.dict(gui.cargar.__globals__, {"RESULTADO": destination}):
                controller.cargar(path)
            status = fixture_message()
            result = controller.resultado
            enabled = not controller.boton_guardar.instate(["disabled"])
            assert bool(result is not None) == valid and enabled == valid, (name, status)
            if valid:
                assert result[2] == 1 and np.isfinite(result[3])
                outcome["inference"][name] = {"status": "PASS", "prediction": result[2],
                                               "confidence": result[3], "input_name": path.name}
                outcome["export"][f"automatic_{name}"] = verify_export(destination)
            else:
                assert status and not destination.exists()
                outcome["inference"][name] = {"status": "PASS", "rejected": True, "message": status}
        outcome["inference"]["unicode_path"] = {"status": "PASS", "fixture": "ruta con espacios y ñ/dígito claro.png"}

        blocked_parent = fixture_dir / "not_a_directory"
        blocked_parent.write_bytes(b"fixture")
        with patch.dict(gui.cargar.__globals__, {"RESULTADO": blocked_parent / "out.jpg"}):
            controller.cargar(cases["valid"][0])
        assert controller.resultado is not None and controller.resultado[2] == 1
        assert not controller.boton_guardar.instate(["disabled"]) and not (blocked_parent / "out.jpg").exists()
        outcome["export"]["forced_error"] = {"export_failed_as_expected": True,
                                            "inference_retained": True, "message": fixture_message()}
        manual = evidence / "exportación manual.png"
        with patch.object(module["filedialog"], "asksaveasfilename", return_value=str(manual)):
            controller.guardar()
        outcome["export"]["manual_after_error"] = verify_export(manual)

        failed = CameraDouble([(False, None)])
        with patch.object(cv2, "VideoCapture", return_value=failed) as capture:
            controller.alternar_camara()
            capture.assert_called_once_with(0)
        assert failed.releases == 1 and controller.camara is None and controller.actualizacion is None
        assert controller.boton_captura.instate(["disabled"]) and controller.fotograma is None
        assert "no devolvió" in controller.estado.get()
        outcome["resources"]["read_failure"] = {"status": "PASS", "released": failed.releases,
                                                "message": controller.estado.get()}

        active = CameraDouble([(True, light)])
        with patch.object(cv2, "VideoCapture", return_value=active):
            controller.alternar_camara()
        after_id = controller.actualizacion
        assert after_id is not None and controller.camara is active
        cancelled = []
        original_cancel = root.after_cancel

        def cancel(identifier):
            cancelled.append(identifier)
            original_cancel(identifier)

        with patch.object(root, "after_cancel", side_effect=cancel):
            controller.cerrar()
        try:
            root.winfo_exists()
        except tk.TclError:
            destroyed = True
        else:
            destroyed = False
        assert after_id in cancelled and active.releases == 1 and destroyed
        assert controller.camara is None and controller.actualizacion is None
        outcome["resources"]["close"] = {"status": "PASS", "released": active.releases,
                                         "timer_cancelled": True, "window_destroyed": True}
    write_json("desktop_validation.json", outcome)
    print("Escritorio: inferencia, exportación y recursos comprobados")


if __name__ == "__main__":
    main()
