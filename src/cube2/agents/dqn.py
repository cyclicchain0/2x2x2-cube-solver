"""DQN with a depth curriculum, using Stable-Baselines3.

Why DQN fits: with reward -1 per move, Q(s, a) is about -(1 + distance after a),
so a well-trained greedy policy follows the BFS table downhill.

Why a curriculum: a random policy almost never solves a deep scramble, so there's
no learning signal. Training starts with positions 1 move from solved and raises
the max depth whenever the agent solves enough of its recent episodes.

    python -m cube2.agents.dqn train --steps 5_000_000 --name dqn
    python -m cube2.agents.dqn eval runs/dqn/model.zip   # or runs/dqn/checkpoint.zip mid-run
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from ..bench import MAX_DEPTH, evaluate, make_test_set, rollout
from ..bfs import BFSSolver
from ..env import Cube2Env, one_hot

RUNS_DIR = Path(__file__).resolve().parents[3] / "runs"

DEFAULTS = dict(
    steps=5_000_000,
    n_envs=16,
    net_arch=[512, 512, 256],
    learning_rate=3e-4,
    buffer_size=1_000_000,
    learning_starts=20_000,
    batch_size=512,
    gamma=0.95,
    train_freq=1,
    gradient_steps=4,
    target_update_interval=10_000,
    exploration_fraction=0.02,
    exploration_final_eps=0.05,
    # curriculum
    threshold=0.9,           # raise the level when this share of recent episodes is solved
    window=2_000,            # ... over this many episodes
    eval_every=250_000,      # env steps between progress evaluations
    eval_max_moves=30,
    seed=0,
)


def max_steps_for(level: int) -> int:
    """Episode length while training at a given curriculum level."""
    return 2 * level + 4


def greedy_policy(model: DQN):
    """(B, 24) states -> (B,) greedy action indices."""
    q_net, device = model.q_net, model.device

    def policy(states: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            q = q_net(torch.as_tensor(one_hot(states), device=device))
        return q.argmax(1).cpu().numpy()
    return policy


class Curriculum(BaseCallback):
    """Raises the scramble depth range (1, level) as the agent improves, and
    periodically scores the greedy policy on a held-fixed test set."""

    def __init__(self, cfg: dict, solver: BFSSolver, progress_path: Path) -> None:
        super().__init__()
        self.cfg = cfg
        self.level = 1
        self.outcomes: deque[bool] = deque(maxlen=cfg["window"])
        self.test = make_test_set(solver, per_depth=50, seed=1)
        self.progress_path = progress_path
        self.next_eval = 0
        self.t0 = time.perf_counter()

    def _apply_level(self) -> None:
        self.training_env.set_attr("scramble_depth", (1, self.level))
        self.training_env.set_attr("max_steps", max_steps_for(self.level))

    def _on_training_start(self) -> None:
        self._apply_level()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.outcomes.append(bool(info["solved"]))
        if (self.level < MAX_DEPTH and len(self.outcomes) == self.outcomes.maxlen
                and np.mean(self.outcomes) >= self.cfg["threshold"]):
            self.level += 1
            self.outcomes.clear()
            self._apply_level()
            print(f"[{self.num_timesteps:>10,} steps] curriculum -> level {self.level}", flush=True)
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.cfg["eval_every"]
            self._evaluate()
        return True

    def _evaluate(self) -> None:
        r = evaluate("progress", lambda s: rollout(greedy_policy(self.model), s, self.cfg["eval_max_moves"]), self.test)
        row = {
            "steps": self.num_timesteps,
            "minutes": (time.perf_counter() - self.t0) / 60,
            "level": self.level,
            "recent_train_solve_rate": float(np.mean(self.outcomes)) if self.outcomes else None,
            "solve_rate": r.solve_rate,
            "by_depth": [round(b.solve_rate, 3) for b in r.by_depth],
        }
        with self.progress_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        # checkpoint, so a stopped run still leaves a model to benchmark
        self.model.save(self.progress_path.parent / "checkpoint.zip")
        depths = " ".join(f"{100 * x:3.0f}" for x in row["by_depth"])
        print(f"[{self.num_timesteps:>10,} steps, {row['minutes']:5.1f} min] level {self.level:>2} | "
              f"test solve {100 * r.solve_rate:5.1f}% | by depth 1-11: {depths}", flush=True)


def train(cfg: dict, name: str) -> Path:
    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    progress = run_dir / "progress.jsonl"
    progress.unlink(missing_ok=True)

    solver = BFSSolver()   # shared by all envs: exact-depth sampling + info["distance"]
    env = VecMonitor(DummyVecEnv([
        (lambda i=i: Cube2Env(scramble_depth=1, exact_depth=True, max_steps=max_steps_for(1),
                              solver=solver, seed=cfg["seed"] + i))
        for i in range(cfg["n_envs"])
    ]))
    model = DQN(
        "MlpPolicy", env,
        learning_rate=cfg["learning_rate"], buffer_size=cfg["buffer_size"],
        learning_starts=cfg["learning_starts"], batch_size=cfg["batch_size"], gamma=cfg["gamma"],
        train_freq=cfg["train_freq"], gradient_steps=cfg["gradient_steps"],
        target_update_interval=cfg["target_update_interval"],
        exploration_fraction=cfg["exploration_fraction"],
        exploration_final_eps=cfg["exploration_final_eps"],
        policy_kwargs=dict(net_arch=cfg["net_arch"]),
        seed=cfg["seed"], verbose=0,
    )
    print(f"Training DQN on {model.device} for {cfg['steps']:,} steps -> {run_dir}", flush=True)
    model.learn(cfg["steps"], callback=Curriculum(cfg, solver, progress))
    path = run_dir / "model.zip"
    model.save(path)
    print(f"Saved {path}", flush=True)
    benchmark(path, name, cfg, solver)
    return path


def benchmark(model_path: Path, name: str, cfg: dict | None = None, solver: BFSSolver | None = None) -> None:
    solver = solver or BFSSolver()
    model = DQN.load(model_path)
    max_moves = (cfg or DEFAULTS)["eval_max_moves"]
    result = evaluate(name, lambda s: rollout(greedy_policy(model), s, max_moves),
                      make_test_set(solver), {**(cfg or {}), "max_moves": max_moves, "policy": "greedy"})
    print(f"Benchmark saved to {result.save()}")
    print(f"solve rate {100 * result.solve_rate:.1f}%, optimal {100 * result.optimal_rate:.1f}%")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m cube2.agents.dqn")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", default="dqn")
    for k, v in DEFAULTS.items():
        if not isinstance(v, list):
            t.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    e = sub.add_parser("eval")
    e.add_argument("model", type=Path)
    e.add_argument("--name", default="dqn")
    args = p.parse_args()
    if args.cmd == "train":
        cfg = {**DEFAULTS, **{k: v for k, v in vars(args).items() if k in DEFAULTS}}
        train(cfg, args.name)
    else:
        benchmark(args.model, args.name)


if __name__ == "__main__":
    main()
