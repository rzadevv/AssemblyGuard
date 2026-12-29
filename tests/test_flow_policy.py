import numpy as np
import pytest

torch = pytest.importorskip('torch')

from assemblyguard.flow_policy import CHUNK, HISTORY, train, windows  # noqa: E402


def test_windows_use_only_the_past_and_express_references_from_the_current_tip():
    observed = np.arange(40.0)[:, None] * np.ones(5)
    reference = np.arange(40.0)[:, None] * np.ones(3) + 100.0
    past, action, done = windows(observed, reference, 30)
    assert past.reshape(40, HISTORY, 5)[20, :, 0].tolist() == list(range(5, 21))
    assert past.reshape(40, HISTORY, 5)[2, :, 0].tolist() == [0.0] * 14 + [1.0, 2.0]
    assert action[20, :, 0].tolist() == [100.0 + k for k in range(CHUNK)]
    assert action[39, :, 0].tolist() == [100.0] * CHUNK
    turned = np.arange(40.0)[:, None] * np.ones(6) + [0.0, 0.0, 0.0, 0.0, 0.0, 7.0]  # column 5 is the twist
    command = np.arange(40.0)[:, None] * np.ones(4) + 100.0
    assert windows(turned, command, 30)[1][20, 0].tolist() == [100.0, 100.0, 100.0, 93.0]
    assert not done[14].any() and done[15].tolist() == [False] * 15 + [True] and done[30].all()


def test_policy_learns_a_constant_push_and_when_to_stop():
    rng = np.random.default_rng(0)
    observed, reference, stops = [], [], []
    for _ in range(12):
        depth = np.linspace(0.0, 1.0, 40) + rng.normal(0.0, 0.001, 40)
        observed.append(np.c_[np.zeros((40, 2)), depth, depth > 0.7].astype(np.float32))
        reference.append(observed[-1][:, :3] + np.float32([0.0, 0.0, 0.5]))
        stops.append(int(np.argmax(depth > 0.7)))
    policy = train(observed, reference, stops, steps=300, seed=0, batch=128, log=lambda _: None)
    generator = torch.Generator().manual_seed(0)
    early, stop_early = policy.plan(observed[0][5 : 5 + HISTORY].ravel(), generator)
    _, stop_late = policy.plan(observed[0][-HISTORY:].ravel(), generator)
    assert early[0, 2] == pytest.approx(0.5, abs=0.1)
    assert stop_early[0] < 0.2 and stop_late[0] > 0.8
