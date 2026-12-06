"""Run the notebook's synthetic sequence against the archived TinyML model."""

import re
from qa_common import ROOT, TINY, TINY_HASH, cells, sha, write_csv, write_json

import numpy as np
import tensorflow as tf


def main():
    header = ROOT / "arduino/S16_HT04_Gestos_TinyML/model.h"
    source = header.read_text(encoding="utf-8")
    payload = re.search(r"model\[\]\s*=\s*\{([^}]+)\}", source, re.S)[1]
    embedded = bytes(int(b, 16) for b in re.findall(r"0x([0-9a-fA-F]{2})\b", payload))
    assert embedded == TINY.read_bytes() and sha(TINY) == TINY_HASH
    assert int(re.search(r"model_len\s*=\s*(\d+)", source)[1]) == len(embedded)

    notebook = cells()
    scope = {"np": np}
    exec(notebook[32].split("\nfig, axs", 1)[0], scope)
    gen, norm = scope["gesto_sintetico"], scope["normalizar"]
    classes = scope["GESTOS"]
    assert classes == ["quieto", "golpe", "flexion"] and scope["N_LECT"] == 119
    simulation_setup = "rng_sim =" + notebook[38].split("rng_sim =", 1)[1].split("print()", 1)[0]
    exec(simulation_setup, scope)
    rng, sequence = scope["rng_sim"], scope["secuencia"]
    assert sequence == ["quieto", "golpe", "quieto", "flexion", "golpe", "flexion"]
    x = scope["X"]
    assert x.shape == (900, 714) and x.dtype == np.float32
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    limits = np.tile([4, 4, 4, 2000, 2000, 2000], (119, 1))
    assert np.all(norm(-limits) == 0) and np.all(norm(limits) == 1)
    probe = np.zeros((119, 6), dtype=np.float32)
    probe[1] = [-4, 0, 4, -2000, 1000, 0]
    np.testing.assert_array_equal(norm(probe)[6:12], [0, 0.5, 1, 0, 0.75, 0.5])

    interpreter = tf.lite.Interpreter(model_path=str(TINY), num_threads=1)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    assert tuple(inp["shape"]) == (1, 714) and tuple(out["shape"]) == (1, 3)
    assert inp["dtype"] == out["dtype"] == np.float32

    def infer(vector):
        interpreter.set_tensor(inp["index"], vector[None])
        interpreter.invoke()
        scores = interpreter.get_tensor(out["index"])[0]
        assert np.isfinite(scores).all()
        return int(scores.argmax()), scores

    led_expression = re.search(r'^    led = (.+?)\s+#', notebook[38], re.M)[1]

    def led_for(k, prob):
        return eval(led_expression, {"__builtins__": {}}, {"k": k, "prob": prob})

    assert led_for(1, [0, 0.70, 0]) == "ON"
    assert led_for(1, [0, np.nextafter(0.70, 0), 0]) == "OFF"
    assert led_for(0, [1, 0, 0]) == "OFF"
    rows = []
    for step, expected in enumerate(sequence, 1):
        raw = gen(expected, rng)
        assert raw.shape == (119, 6) and np.all(np.abs(raw) <= limits)
        vector = norm(raw)
        assert vector.shape == (714,) and vector.dtype == np.float32
        assert np.isfinite(vector).all() and vector.min() >= 0 and vector.max() <= 1
        k, prob = infer(vector)
        led = led_for(k, prob)
        confidence = float(prob[k])
        expected_led = "OFF" if expected == "quieto" else "ON"
        rows.append(dict(step=step, expected=expected, prediction=classes[k], confidence=confidence,
                         led=led, expected_led=expected_led, correct=int(expected == classes[k]),
                         led_matches=int(led == expected_led), normalized_min=float(vector.min()),
                         normalized_max=float(vector.max())))
    correct = sum(infer(v)[0] == int(y) for v, y in zip(scope["Xte"], scope["Yte"]))
    write_csv("tinyml_validation.csv", rows)
    write_json("tinyml_summary.json", dict(
        sha256=sha(TINY), header_payload_bytes=len(embedded), signal_order=["aX", "aY", "aZ", "gX", "gY", "gZ"],
        window_shape=[119, 6], normalization_range=[float(x.min()), float(x.max())], simulation_seed=123,
        split_seed=7, synthetic_test_correct=correct, synthetic_test_total=len(scope["Yte"]),
        sequence_correct=sum(r["correct"] for r in rows), led_matches=sum(r["led_matches"] for r in rows),
        led_threshold=0.70, threshold_boundary_verified=True, threads=1, scope="software/synthetic"))
    print(f"Secuencia: {sum(r['correct'] for r in rows)}/6, conjunto sintético: {correct}/{len(scope['Yte'])}")
    return int(not all(r["correct"] and r["led_matches"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
