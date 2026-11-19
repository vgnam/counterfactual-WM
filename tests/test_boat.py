import hashlib

import numpy as np

from cwm.sims import boat

CURRENT = dict(current=.5, eddies=.4, length=10, drift=.3)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def test_uniform_current_moves_the_boat_by_a_constant_shift():
    uniform = dict(CURRENT, eddies=0)
    states, actions, eps = boat.episode(0, uniform)
    end = boat.step(states[0], actions[0, 0], eps, uniform)
    np.testing.assert_allclose(end[:2] - states[0, :2],
                               [np.cos(np.pi * actions[0, 0]) + .5 * eps, np.sin(np.pi * actions[0, 0])])


def test_episodes_and_frames_are_deterministic(tmp_path):
    a, b = boat.episode(3, CURRENT), boat.episode(3, CURRENT)
    np.testing.assert_array_equal(a[0], b[0])
    frame = boat.render(*a[0][0])
    assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8
    boat.collect(tmp_path, CURRENT, episodes=2, workers=1)
    r = np.load(tmp_path / "rollouts.npz")
    assert r["physical"].shape == (2, 3, 2) and r["epsilon"].shape == (2, 2, 2)
    np.testing.assert_array_equal(np.load(tmp_path / "frames.npy")[0, 0], boat.render(*boat.episode(0, CURRENT)[0][0]))
