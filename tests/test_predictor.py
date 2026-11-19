import numpy as np
import pytest
import torch

from cwm import predictor


def brute_history(episodes, length, context):
    out = np.zeros((episodes * length, context), dtype=np.int64)
    for e in range(episodes):
        for t in range(length):
            past = [e * length + s + 1 for s in range(max(0, t - context + 1), t + 1)]
            out[e * length + t, context - len(past):] = past
    return out


@pytest.mark.parametrize("context", [1, 2, 4])
def test_history_indices_right_align_the_episode_past(context):
    np.testing.assert_array_equal(predictor.history_indices(3, 5, context).numpy(), brute_history(3, 5, context))


def test_split_is_by_whole_episode_and_nested_in_the_limit():
    fit, validation, reserved = predictor.split_episodes(100, seed=0)
    assert len(fit) == 80 and len(validation) + len(reserved) == 20
    assert not set(fit.tolist()) & set(validation.tolist()) and not set(validation.tolist()) & set(reserved.tolist())
    small, v2, _ = predictor.split_episodes(100, seed=0, limit=20)
    assert set(small.tolist()) <= set(fit.tolist()) and torch.equal(validation, v2)


def toy(episodes=40, length=3, d=6, a=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    actions = torch.rand(episodes, length, a, generator=g) * 2 - 1
    z = torch.zeros(episodes, length + 1, d)
    z[:, 0] = torch.randn(episodes, d, generator=g)
    w = torch.randn(a, d, generator=g)
    for t in range(length):
        z[:, t + 1] = z[:, t] + actions[:, t] @ w
    return z.half(), actions.numpy()


def test_fit_and_both_prediction_paths_agree(tmp_path):
    z, actions = toy()
    meta = predictor.fit(tmp_path / "fit", z, actions, history=2, anchor_time=2, hidden=[16, 16], steps=20,
                         validation_interval=10, device="cpu")
    assert meta["fit_episodes"] == 32 and np.isfinite(meta["held_mse"])
    episodes = predictor.predict_episodes(tmp_path / "fit" / "fit.pt", z, actions, device="cpu")
    one = predictor.predict(tmp_path / "fit" / "fit.pt", z[:, 1:3], torch.as_tensor(actions[:, 1:3]),
                            torch.as_tensor(actions[:, 2:3]), device="cpu")
    torch.testing.assert_close(one[:, 0], episodes[:, 2], rtol=1e-5, atol=1e-5)
