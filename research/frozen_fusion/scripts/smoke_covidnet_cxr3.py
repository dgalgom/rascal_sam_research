"""Label-free smoke test of COVIDNet-CXR-3 (plan model M02) on a public example.

Mirrors upstream inference.py with --is_medusa_backbone (the documented path
for CXR-3): two inputs, softmax output, 2 classes {0: negative, 1: positive}.
Also checks determinism, batch parity and lists the op feeding the softmax so a
pre-softmax logit tensor can be registered.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

tf1 = tf.compat.v1
tf1.disable_eager_execution()


# --- copied semantics of upstream data.py (process_image_file*) -----------
def crop_top(img, percent=0.15):
    return img[int(img.shape[0] * percent):]


def central_crop(img):
    size = min(img.shape[0], img.shape[1])
    oh, ow = int((img.shape[0] - size) / 2), int((img.shape[1] - size) / 2)
    return img[oh:oh + size, ow:ow + size]


def process_image_file(path, size, top_percent=0.08, crop=True):
    img = cv2.imread(str(path))
    img = crop_top(img, percent=top_percent)
    if crop:
        img = central_crop(img)
    return cv2.resize(img, (size, size))


def process_image_file_medusa(path, size):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (size, size)).astype("float64")
    img -= img.mean()
    img /= img.std()
    return np.expand_dims(img, -1)
# -------------------------------------------------------------------------


def main(weights_dir: str, image_paths: list[str]) -> None:
    report = {"tensorflow": tf.__version__}
    graph = tf1.Graph()
    with graph.as_default():
        saver = tf1.train.import_meta_graph(str(Path(weights_dir) / "model.meta"))
        sess = tf1.Session(graph=graph)
        saver.restore(sess, str(Path(weights_dir) / "model"))
        x480 = graph.get_tensor_by_name("input_2:0")
        x256 = graph.get_tensor_by_name("input_1:0")
        out = graph.get_tensor_by_name("softmax/Softmax:0")
        report["input_2_shape"] = str(x480.shape)
        report["input_1_shape"] = str(x256.shape)
        report["softmax_shape"] = str(out.shape)
        report["softmax_input_op"] = [t.name for t in out.op.inputs]
        logit_t = out.op.inputs[0]

        xa = np.stack([process_image_file(p, 480, top_percent=0, crop=False).astype("float32") / 255.0
                       for p in image_paths])
        xb = np.stack([process_image_file_medusa(p, 256) for p in image_paths])
        feed = {x480: xa, x256: xb}
        # learning-phase placeholder, if present, must be False for inference
        try:
            lp = graph.get_tensor_by_name("keras_learning_phase:0")
            feed[lp] = False
            report["keras_learning_phase_fed"] = True
        except KeyError:
            report["keras_learning_phase_fed"] = False

        probs, logits = sess.run([out, logit_t], feed_dict=feed)
        probs2 = sess.run(out, feed_dict=feed)
        singles = []
        for i in range(len(image_paths)):
            f = {x480: xa[i:i + 1], x256: xb[i:i + 1]}
            if report["keras_learning_phase_fed"]:
                f[lp] = False
            singles.append(sess.run(out, feed_dict=f))
        singles = np.concatenate(singles)

    report["deterministic_repeat_max_abs_diff"] = float(np.abs(probs - probs2).max())
    report["batch1_vs_batchN_max_abs_diff"] = float(np.abs(probs - singles).max())
    report["rows_sum_to_1"] = bool(np.allclose(probs.sum(1), 1, atol=1e-5))
    report["all_finite"] = bool(np.isfinite(probs).all() and np.isfinite(logits).all())
    report["class_order"] = {0: "negative", 1: "positive"}
    report["example"] = {Path(p).name: {"p_negative": round(float(r[0]), 4), "p_positive": round(float(r[1]), 4),
                                        "logits": [round(float(v), 4) for v in l]}
                         for p, r, l in zip(image_paths, probs, logits)}
    json.dump(report, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
