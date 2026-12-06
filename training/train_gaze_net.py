"""Train the compact DenseElNet on rendered eyes and export an INT8 TFLite model.

    python -m training.train_gaze_net

Fine-tune it on pictures from training/record_eyes.py:

    python -m training.train_gaze_net --real recordings/me.npz --init models/dense_el_net_weights.npz \
        --images 6000 --epochs 6 --out models/my_gaze_net.tflite
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eyecom.synthetic_eye import EYE_HEIGHT, EYE_WIDTH, EyeLabel, close_eye, label_mask, random_style, render_eye

SCALE = np.array([EYE_WIDTH, EYE_HEIGHT] * 4, np.float32)


def make_examples(args):
    count, seed = args
    rng = np.random.default_rng(seed)
    images = np.empty((count, EYE_HEIGHT, EYE_WIDTH, 1), np.uint8)
    masks = np.empty((count, EYE_HEIGHT // 2, EYE_WIDTH // 2), np.uint8)
    ellipses = np.empty((count, 8), np.float32)
    opened = np.empty((count, 1), np.float32)
    for i in range(count):
        style = random_style(rng)
        if rng.random() < 0.12:
            style = close_eye(style, rng.uniform(0.0, 0.15))
        image, label = render_eye(tuple(rng.uniform(-1.1, 1.1, 2)), style, rng)
        images[i, :, :, 0] = image
        masks[i] = label_mask(label)
        ellipses[i] = np.array(label.iris + label.pupil, np.float32) / SCALE
        opened[i] = label.is_open
    return images, masks, ellipses, opened


def make_dataset(count: int, seed: int, workers: int = 6):
    chunk = 500
    jobs = [(min(chunk, count - i), seed * 100_000 + i) for i in range(0, count, chunk)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(make_examples, jobs))
    return tuple(np.concatenate(group) for group in zip(*parts))


def load_real(path: Path, count: int, seed: int = 0):
    """Augment recorded eyes up to count samples."""
    rng = np.random.default_rng(seed)
    with np.load(path) as saved:
        source, truth, is_open = saved["images"], saved["ellipses"], saved["opened"]
    picks = np.concatenate([rng.permutation(len(source)) for _ in range(-(-count // len(source)))])[:count]
    images = np.empty((count, EYE_HEIGHT, EYE_WIDTH, 1), np.uint8)
    masks = np.empty((count, EYE_HEIGHT // 2, EYE_WIDTH // 2), np.uint8)
    ellipses = truth[picks].copy()
    for i, pick in enumerate(picks):
        dx, dy = rng.integers(-8, 9, 2)
        padded = np.pad(source[pick], 8, mode="edge").astype(np.float32)
        image = padded[8 - dy : 8 - dy + EYE_HEIGHT, 8 - dx : 8 - dx + EYE_WIDTH]
        image = image * rng.uniform(0.6, 1.4) + rng.uniform(-20, 20) + rng.normal(0, rng.uniform(0, 6), image.shape)
        images[i, :, :, 0] = np.clip(image, 0, 255)
        ellipses[i] += np.array([dx, dy, 0, 0] * 2)
        e = ellipses[i]
        masks[i] = label_mask(EyeLabel(tuple(e[:4]), tuple(e[4:]), bool(is_open[pick])))
    return images, masks, (ellipses / SCALE).astype(np.float32), is_open[picks].astype(np.float32)[:, None]


def train(data, epochs: int, batch: int, init: Path | None = None):
    import tensorflow as tf

    from training.dense_el_net import build_dense_el_net

    images, masks, ellipses, opened = data
    model = build_dense_el_net()
    if init:
        with np.load(init) as saved:
            model.set_weights([saved[name] for name in saved.files])

    def seg_loss(target, logits):
        target = tf.one_hot(tf.cast(target, tf.int32), 3)
        entropy = tf.nn.softmax_cross_entropy_with_logits(target, logits)
        # pupil is small, so weight it up and add dice overlap
        weights = tf.reduce_sum(target * tf.constant([1.0, 2.0, 4.0]), -1)
        probs = tf.nn.softmax(logits)
        overlap = tf.reduce_sum(target * probs, (1, 2))
        total = tf.reduce_sum(target + probs, (1, 2))
        dice = 1 - (2 * overlap + 1) / (total + 1)
        return tf.reduce_mean(entropy * weights) + tf.reduce_mean(dice)

    steps = epochs * (len(images) // batch)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1e-3 if init else 4e-3, steps, 0.02)),
        loss={"seg": seg_loss, "ellipse": "mae", "open": "binary_crossentropy"},
        loss_weights={"seg": 1.0, "ellipse": 5.0, "open": 0.3},
        jit_compile=True,
    )
    # closed eyes have no ellipse to learn from
    weights = {"seg": np.ones(len(images)), "ellipse": opened[:, 0], "open": np.ones(len(images))}
    model.fit(
        images.astype(np.float32) / 255.0,
        {"seg": masks, "ellipse": ellipses, "open": opened},
        sample_weight=weights, epochs=epochs, batch_size=batch, shuffle=True, verbose=2,
    )
    return model


def quantize(model, images) -> bytes:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: (
        [images[i : i + 1].astype(np.float32) / 255.0] for i in range(min(300, len(images)))
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def evaluate(path: Path, data, source: str) -> dict:
    from eyecom.eye_net import EyeNet

    images, _, ellipses, opened = data
    net = EyeNet(path)
    iris, pupil, missed, false_open = [], [], 0, 0
    for image, ellipse, is_open in zip(images, ellipses, opened):
        result = net.predict(image[:, :, 0])
        if not is_open:
            false_open += result is not None
            continue
        if result is None:
            missed += 1
            continue
        truth = ellipse * SCALE
        iris.append(np.hypot(*(np.array(result.iris) - truth[:2])))
        pupil.append(np.hypot(*(np.array(result.pupil) - truth[4:6])))
    closed = int(len(opened) - opened.sum())
    return {
        "data": source,
        "test_images": len(images),
        "iris_center_error_px": {"median": round(float(np.median(iris)), 2), "p95": round(float(np.percentile(iris, 95)), 2)},
        "pupil_center_error_px": {"median": round(float(np.median(pupil)), 2), "p95": round(float(np.percentile(pupil, 95)), 2)},
        "open_eyes_missed": round(missed / max(1, len(opened) - closed), 4),
        "closed_eyes_not_detected": round(false_open / max(1, closed), 4),
        "input_px": [EYE_WIDTH, EYE_HEIGHT],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("models/dense_el_net_int8.tflite"))
    parser.add_argument("--images", type=int, default=24000)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--real", type=Path, help="recording to mix in, half and half with rendered eyes")
    parser.add_argument("--init", type=Path, help="start from these saved weights")
    args = parser.parse_args()

    started = time.time()
    data = make_dataset(args.images // 2 if args.real else args.images, seed=1)
    if args.real:
        real = load_real(args.real, args.images // 2)
        data = tuple(np.concatenate(pair) for pair in zip(data, real))
        # mix both kinds so quantization sees both
        order = np.random.default_rng(0).permutation(len(data[0]))
        data = tuple(part[order] for part in data)
    print(f"prepared {len(data[0])} eyes in {time.time() - started:.0f}s", flush=True)
    model = train(data, args.epochs, args.batch, args.init)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(quantize(model, data[0]))
    if not args.real:  # kept so the network can be fine-tuned later
        np.savez(args.out.parent / "dense_el_net_weights.npz", *(w.numpy() for w in model.weights))
    report = evaluate(args.out, make_dataset(1500, seed=2), "rendered eyes, not real people")
    report.update(parameters=int(model.count_params()), size_kb=round(args.out.stat().st_size / 1024, 1),
                  training_images=args.images, epochs=args.epochs)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
