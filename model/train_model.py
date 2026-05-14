"""
model/train_model.py
--------------------
Standalone one-time script that trains the 14-class CNN and saves it as
model/model.h5.  Run this ONCE before starting main.py.

Classes 0-9  : MNIST handwritten digits (downloaded automatically).
Classes 10-13: Synthetic images of  +  -  *  /  drawn with cv2.

Architecture : Conv2D(32) → MaxPool → Conv2D(64) → MaxPool →
               Flatten → Dense(128, relu) → Dense(14, softmax)

Connects to: character_recognizer.py (loads the saved model/model.h5).
"""

import os
import sys

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

_OUT_PATH  = os.path.join(os.path.dirname(__file__), "model.h5")
_IMG_SIZE  = 28
_N_CLASSES = 14
_LABELS    = list("0123456789+-*/")


# ── Synthetic operator image generator ────────────────────────────────────────

def _make_op_image(char: str) -> np.ndarray:
    """Draw one operator character on a 28×28 canvas with a random small offset."""
    img = np.zeros((_IMG_SIZE, _IMG_SIZE), dtype=np.uint8)
    cx, cy = _IMG_SIZE // 2, _IMG_SIZE // 2
    ox, oy = np.random.randint(-3, 4), np.random.randint(-3, 4)
    r = np.random.randint(7, 11)

    if char == "+":
        cv2.line(img, (cx + ox, cy - r + oy), (cx + ox, cy + r + oy), 255, 2)
        cv2.line(img, (cx - r + ox, cy + oy), (cx + r + ox, cy + oy), 255, 2)
    elif char == "-":
        cv2.line(img, (cx - r + ox, cy + oy), (cx + r + ox, cy + oy), 255, 2)
    elif char == "*":
        cv2.line(img, (cx - r + ox, cy - r + oy), (cx + r + ox, cy + r + oy), 255, 2)
        cv2.line(img, (cx + r + ox, cy - r + oy), (cx - r + ox, cy + r + oy), 255, 2)
        cv2.line(img, (cx - r + ox, cy + oy),     (cx + r + ox, cy + oy),     255, 2)
    elif char == "/":
        cv2.line(img, (cx - r + ox, cy + r + oy), (cx + r + ox, cy - r + oy), 255, 2)
    return img


def _generate_operators(n_per_class: int = 3000):
    """Return (X, y) numpy arrays for all four operators."""
    X, y = [], []
    for idx, op in enumerate("+-*/", start=10):
        for _ in range(n_per_class):
            X.append(_make_op_image(op))
            y.append(idx)
    X = np.array(X, dtype=np.float32)[..., np.newaxis] / 255.0
    return X, np.array(y, dtype=np.int32)


# ── Model definition ──────────────────────────────────────────────────────────

def _build_model() -> keras.Model:
    """Build and compile the 14-class CNN."""
    inp = keras.Input(shape=(_IMG_SIZE, _IMG_SIZE, 1))
    x   = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inp)
    x   = layers.MaxPooling2D()(x)
    x   = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x   = layers.MaxPooling2D()(x)
    x   = layers.Flatten()(x)
    x   = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(_N_CLASSES, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("[train] Loading MNIST …")
    (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()
    x_tr = x_tr[..., np.newaxis].astype(np.float32) / 255.0
    x_te = x_te[..., np.newaxis].astype(np.float32) / 255.0

    print("[train] Generating synthetic operator images …")
    x_op_tr, y_op_tr = _generate_operators(n_per_class=3000)
    x_op_te, y_op_te = _generate_operators(n_per_class=500)

    X_train = np.concatenate([x_tr, x_op_tr])
    Y_train = np.concatenate([y_tr, y_op_tr])
    X_test  = np.concatenate([x_te, x_op_te])
    Y_test  = np.concatenate([y_te, y_op_te])

    perm = np.random.permutation(len(X_train))
    X_train, Y_train = X_train[perm], Y_train[perm]

    model = _build_model()
    model.summary()

    print("[train] Training for 10 epochs …")
    model.fit(X_train, Y_train, epochs=10, batch_size=128,
              validation_data=(X_test, Y_test))

    os.makedirs(os.path.dirname(_OUT_PATH), exist_ok=True)
    model.save(_OUT_PATH)
    print(f"[train] Model saved → {_OUT_PATH}")
