import numpy as np
import pytest

from cube2 import ACTIONS, OBS_SIZE, Cube2Env, apply_moves, one_hot, solved_state


def test_reset_and_solve_with_optimal_actions(solver):
    env = Cube2Env(scramble_depth=8, solver=solver, seed=0)
    for _ in range(20):
        obs, info = env.reset()
        assert obs.shape == (OBS_SIZE,) and obs.dtype == np.float32 and obs.sum() == 24
        plan = solver.solve(env.state)
        assert info["distance"] == len(plan)
        total = 0.0
        for k, move in enumerate(plan):
            obs, reward, terminated, truncated, info = env.step(ACTIONS.index(move))
            total += reward
            assert info["distance"] == len(plan) - k - 1
            assert terminated == (k == len(plan) - 1) and not truncated
        assert total == -len(plan) and (len(plan) == 0 or info["solved"])


def test_exact_depth_curriculum(solver):
    env = Cube2Env(scramble_depth=(3, 5), exact_depth=True, solver=solver, seed=1)
    depths = {env.reset()[1]["distance"] for _ in range(50)}
    assert depths <= {3, 4, 5} and len(depths) > 1
    assert env.reset(options={"depth": 11})[1]["distance"] == 11


def test_truncation():
    env = Cube2Env(scramble_depth=5, max_steps=3, seed=2)
    env.reset(options={"scramble": "R U F"})
    results = [env.step(0) for _ in range(3)]   # U U U: never solves "R U F"
    assert [r[3] for r in results] == [False, False, True]


def test_reset_options(solver):
    env = Cube2Env(solver=solver)
    assert env.reset(options={"scramble": "R U"})[1]["distance"] == 2
    # a state turned with D/L/B is normalised into the fixed-corner frame
    state = apply_moves(solved_state(), ["D", "L'"])
    _, info = env.reset(options={"state": state})
    assert info["distance"] == solver.distance(state) == 2


def test_seeding_is_reproducible():
    a, b = Cube2Env(seed=5), Cube2Env(seed=5)
    assert all((a.reset()[0] == b.reset()[0]).all() for _ in range(5))


def test_one_hot_batches():
    assert one_hot(np.zeros((7, 24), dtype=np.uint8)).shape == (7, OBS_SIZE)


def test_gymnasium_checker():
    gym = pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    check_env(Cube2Env(seed=0), skip_render_check=True)
