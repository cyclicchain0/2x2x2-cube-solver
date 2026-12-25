"""The DQN exported to web/models must be a faithful, self-consistent copy (numpy only, no torch)."""

import json
from pathlib import Path

import numpy as np

from cube2 import FIXED_CORNER_MOVES, one_hot

MODELS = Path(__file__).resolve().parents[1] / "web" / "models"


def load(name="dqn"):
    meta = json.loads((MODELS / f"{name}.json").read_text())
    flat = np.frombuffer((MODELS / f"{name}.bin").read_bytes(), dtype="<f4")
    layers, off = [], 0
    for n_in, n_out in zip(meta["sizes"], meta["sizes"][1:]):
        W = flat[off:off + n_in * n_out].reshape(n_out, n_in); off += n_in * n_out
        b = flat[off:off + n_out]; off += n_out
        layers.append((W, b))
    assert off == flat.size, "file size does not match layer sizes"
    return meta, layers


def forward(layers, x):
    for i, (W, b) in enumerate(layers):
        x = x @ W.T + b
        if i < len(layers) - 1:
            x = np.maximum(x, 0)
    return x


def test_exported_weights_reproduce_reference_q_values():
    meta, layers = load()
    states = np.array(meta["check"]["states"], dtype=np.uint8)
    q = forward(layers, one_hot(states).astype(np.float64))
    assert np.abs(q - np.array(meta["check"]["q"])).max() < 1e-3


def test_export_metadata():
    meta, _ = load()
    assert meta["actions"] == list(FIXED_CORNER_MOVES)
    assert meta["sizes"][0] == 144 and meta["sizes"][-1] == len(FIXED_CORNER_MOVES)
