"""Compact DenseElNet based on EllSeg (Kothari et al., 2021).

Shrunk for the Pi Zero 2 W: fewer channels, half-resolution masks, no ellipse
angle, and an extra open/closed output for blinks.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from eyecom.synthetic_eye import EYE_HEIGHT, EYE_WIDTH


def _conv(x, channels, kernel, stride=1):
    x = layers.Conv2D(channels, kernel, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def _down_block(x, inner, out):
    x1 = _conv(x, inner, 3)
    x21 = layers.Concatenate()([x, x1])
    x22 = _conv(_conv(x21, inner, 1), inner, 3)
    x31 = layers.Concatenate()([x21, x22])
    x32 = _conv(_conv(x31, inner, 1), inner, 3)
    skip = layers.Concatenate()([x32, x])
    return skip, layers.AveragePooling2D(2)(_conv(skip, out, 1))


def _up_block(x, skip, out):
    x = layers.UpSampling2D(2, interpolation="nearest")(x)
    x = layers.Concatenate()([x, skip])
    x1 = _conv(_conv(x, out, 1), out, 3)
    x2 = layers.Concatenate()([x, x1])
    return _conv(_conv(x2, out, 1), out, 3)


def build_dense_el_net(base: int = 8, growth: float = 1.4) -> tf.keras.Model:
    inputs = layers.Input((EYE_HEIGHT, EYE_WIDTH, 1), name="eye")
    x = _conv(inputs, base, 3, stride=2)
    skips, channels = [], base
    for _ in range(3):
        channels = int(round(channels * growth))
        skip, x = _down_block(x, base, channels)
        skips.append(skip)
    bottleneck = _conv(_conv(x, channels, 3), channels, 3)
    x = bottleneck
    for skip, width in zip(reversed(skips), (2 * base, base * 3 // 2, base)):
        x = _up_block(x, skip, width)
    seg = layers.Conv2D(3, 1, name="seg")(x)

    y = layers.AveragePooling2D(2)(_conv(bottleneck, 24, 1))
    y = layers.Dense(48, activation="relu")(layers.Flatten()(y))
    # Iris then pupil: center x, center y, radius x, radius y as fractions of the crop.
    ellipse = layers.Dense(8, activation="sigmoid", name="ellipse")(y)
    is_open = layers.Dense(1, activation="sigmoid", name="open")(y)
    return tf.keras.Model(inputs, {"seg": seg, "ellipse": ellipse, "open": is_open}, name="dense_el_net")
