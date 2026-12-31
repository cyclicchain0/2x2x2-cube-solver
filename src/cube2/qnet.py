"""A trained Q-network as plain numpy, loaded from the files in web/models.

No torch needed: the network is a ReLU MLP, so inference is a few matrix products.
Used by the guided search and by anything else that only needs to *run* the network.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .coords import normalize
from .env import one_hot

WEB_MODELS = Path(__file__).resolve().parents[2] / "web" / "models"


class QNet:
    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], meta: dict | None = None) -> None:
        # float64 so Python and the JS port (which accumulates in float64) agree to ~1e-12
        self.layers = [(W.astype(np.float64), b.astype(np.float64)) for W, b in layers]
        self.meta = meta or {}

    @classmethod
    def from_web(cls, name: str = "dqn", directory: Path = WEB_MODELS) -> "QNet":
        meta = json.loads((directory / f"{name}.json").read_text())
        flat = np.frombuffer((directory / f"{name}.bin").read_bytes(), dtype="<f4")
        layers, off = [], 0
        for n_in, n_out in zip(meta["sizes"], meta["sizes"][1:]):
            W = flat[off:off + n_in * n_out].reshape(n_out, n_in); off += n_in * n_out
            b = flat[off:off + n_out]; off += n_out
            layers.append((W, b))
        if off != flat.size:
            raise ValueError("model file size does not match its layer sizes")
        return cls(layers, meta)

    def q(self, states: np.ndarray) -> np.ndarray:
        """Q-values for the 9 moves: (24,) -> (9,) or (B, 24) -> (B, 9). Any cube orientation."""
        s = np.asarray(states)
        x = one_hot(normalize(s)).astype(np.float64)
        for i, (W, b) in enumerate(self.layers):
            x = x @ W.T + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0)
        return x
