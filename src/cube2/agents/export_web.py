"""Export a trained DQN to web/models/ so the browser app can run it.

    python -m cube2.agents.export_web runs/dqn/model.zip --name dqn

Writes <name>.bin (all weights as little-endian float32, layer by layer: W then b,
W stored (out, in) row-major) and <name>.json (layer sizes, benchmark summary, and
reference Q-values that tests use to check the Python and JS forward passes agree).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN

from ..bench import make_test_set
from ..bfs import BFSSolver
from ..env import one_hot
from ..qnet import QNet
from .dqn_search import DEFAULT_WEIGHT, best_first_search

WEB_MODELS = Path(__file__).resolve().parents[3] / "web" / "models"


def export(model_path: Path, name: str, out_dir: Path = WEB_MODELS) -> None:
    model = DQN.load(model_path, device="cpu")
    linears = [m for m in model.q_net.q_net if isinstance(m, torch.nn.Linear)]
    sizes = [linears[0].in_features] + [l.out_features for l in linears]
    blob = b"".join(
        a.detach().numpy().astype("<f4").tobytes()
        for l in linears for a in (l.weight, l.bias))

    solver = BFSSolver()
    test = make_test_set(solver, per_depth=2, seed=7)
    with torch.no_grad():
        q = model.q_net(torch.as_tensor(one_hot(test.states))).numpy()

    bench = Path(__file__).resolve().parents[3] / "bench" / "results" / f"{name}.json"
    summary = json.loads(bench.read_text()) if bench.exists() else {}
    meta = {
        "name": name,
        "sizes": sizes,
        "actions": ["U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2"],
        "max_moves": 30,
        "solve_rate_by_depth": [round(b["solve_rate"], 3) for b in summary.get("by_depth", [])],
        "check": {"states": test.states.tolist(), "q": q.round(6).tolist()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.bin").write_bytes(blob)
    (out_dir / f"{name}.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")

    # Reference results of the guided search, so the browser can check its port against Python.
    qnet = QNet.from_web(name, out_dir)
    sample = make_test_set(solver, per_depth=3, seed=9)
    ref = [best_first_search(qnet, s) for s in sample.states]
    meta["search_check"] = {
        "weight": DEFAULT_WEIGHT,
        "states": sample.states.tolist(),
        "moves": [r.moves for r in ref],
        "expansions": [r.expansions for r in ref],
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    print(f"Wrote {out_dir / (name + '.bin')} ({len(blob) / 1e6:.2f} MB), layers {sizes}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m cube2.agents.export_web")
    p.add_argument("model", type=Path)
    p.add_argument("--name", default="dqn")
    a = p.parse_args()
    export(a.model, a.name)
