import numpy as np
import pytest

torch = pytest.importorskip('torch')
import plug_controls  # noqa: E402
import plug_practice  # noqa: E402

from assemblyguard import attempts, learned  # noqa: E402
from assemblyguard.flow_policy import Corrector, FlowPolicy  # noqa: E402
from assemblyguard.plug_cell import SimulationError  # noqa: E402


@pytest.fixture
def saved(tmp_path):
    """Save an untrained policy and a corrector for the tests."""
    torch.manual_seed(0)
    policy = FlowPolicy(20, 4)
    policy.action_std[:] = 1e-4
    torch.nn.init.constant_(policy.done.bias, -20.0)
    torch.save(policy.state_dict(), tmp_path / 'policy.pt')
    net = Corrector(256 + 20 + 9, 17)
    torch.save(net.state_dict(), tmp_path / 'correction.pt')
    return tmp_path, net


def test_an_untrained_correction_leaves_the_policy_unchanged(saved, monkeypatch):
    monkeypatch.setattr(attempts, 'MAX_TICKS', 8)
    plain, trace = attempts.attempt(5, saved[0] / 'policy.pt', [2.0], 'none')
    corrected, same = attempts.attempt(5, saved[0] / 'policy.pt', [2.0], 'none', saved[0] / 'correction.pt')
    assert np.array_equal(trace, same) and plain['final'] == corrected['final']


def test_corrections_without_their_policy_are_refused(saved):
    with pytest.raises(AttributeError):
        attempts.attempt(5, None, [2.0], 'none', saved[0] / 'correction.pt')


def test_corrections_are_bounded_and_held_between_decisions(saved, monkeypatch):
    monkeypatch.setattr(attempts, 'MAX_TICKS', 8)
    root, net = saved
    torch.nn.init.constant_(net.actor[-1].bias, 50.0)
    torch.save(net.state_dict(), root / 'correction.pt')
    plain, moved = (
        learned.Learned(root / 'policy.pt', 5),
        learned.Corrected(root / 'policy.pt', root / 'correction.pt', 5),
    )
    seen, still = np.full(20, 0.001), np.zeros(4)
    for tick in range(5):
        shift = moved.act(seen, still)[0] - plain.act(seen, still)[0]
        assert shift == pytest.approx(learned.CORRECTION)
        assert len(moved.taken) == tick // learned.CORRECT_EVERY + 1


def test_practice_records_one_row_per_correction_and_pays_only_for_parts_that_hold(saved, monkeypatch):
    for module in (attempts, plug_practice):
        monkeypatch.setattr(module, 'MAX_TICKS', 9)
    root, net = saved
    out = plug_practice.practise(5, root / 'policy.pt', root / 'correction.pt')
    assert len(out['seen']) == len(out['taken']) == len(out['known']) == len(out['reward']) == 5
    assert out['known'].shape[1] == 17 and out['seen'].shape[1] == 285
    assert (
        out['known'][0, -1] == pytest.approx(out['known'][1, -1], abs=0.2) and out['known'][0, -1] < 0.0
    )  # still above the socket
    assert not out['success']
    # the sum of the hint must not depend on the motion
    torch.nn.init.constant_(net.actor[-1].bias, 50.0)
    torch.save(net.state_dict(), root / 'correction.pt')
    other = plug_practice.practise(5, root / 'policy.pt', root / 'correction.pt')
    assert np.abs(out['reward'] - other['reward']).max() > 1e-3
    assert out['reward'].sum() == pytest.approx(other['reward'].sum(), abs=1e-5)
    monkeypatch.setattr(plug_practice, 'HINT', 0.0)
    assert plug_practice.practise(5, root / 'policy.pt', root / 'correction.pt')['reward'].sum() == pytest.approx(
        -5 * plug_practice.TIME_COST * 2 / 9
    )


def test_practice_uses_the_push_limit(saved, monkeypatch):
    monkeypatch.setattr(attempts, 'MAX_TICKS', 4)
    asked = []
    monkeypatch.setattr(attempts, 'gentle', lambda target, seen, extra_n: asked.append(extra_n) or target)
    plug_practice.practise(5, saved[0] / 'policy.pt', saved[0] / 'correction.pt', 8.0)
    assert asked == [8.0] * 4


def test_advantages_match_the_direct_sum():
    reward, value = np.array([0.0, -1.0, 2.0]), np.array([0.5, 0.2, -0.3])
    k = plug_practice.TRACE
    d = [0.0 + 0.2 - 0.5, -1.0 - 0.3 - 0.2, 2.0 + 0.3]
    assert plug_practice.advantages(reward, value) == pytest.approx(
        [d[0] + k * d[1] + k * k * d[2], d[1] + k * d[2], d[2]]
    )


def test_learning_moves_corrections_toward_what_paid():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = Corrector(6, 2)
    torch.nn.init.constant_(net.log_std, -1.0)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(25):
        attempts = []
        for _ in range(64):
            seen = rng.normal(size=(4, 6)).astype(np.float32)
            with torch.no_grad():
                mean = net.actor(torch.as_tensor(seen)).numpy()
            taken = (mean + rng.normal(size=(4, 4)) * net.log_std.exp().detach().numpy()).astype(np.float32)
            attempts.append(dict(seen=seen, known=np.zeros((4, 2), np.float32), taken=taken, reward=taken[:, 0]))
        plug_practice.learn(net, optimiser, attempts, only_critic=False, batch=128)
    with torch.no_grad():
        mean = net.actor(torch.as_tensor(rng.normal(size=(256, 6)), dtype=torch.float32)).mean(0)
    assert mean[0] > 0.3 and mean[1:].abs().max() < mean[0] / 2


def test_teacher_search_starts_from_the_current_teacher():
    import plug_teacher_search

    from assemblyguard.teacher import WIDE

    assert vars(plug_teacher_search.motion(plug_teacher_search.CENTRE)) == pytest.approx(vars(WIDE))


def test_a_simulator_error_gives_no_training_data(saved, monkeypatch):
    def fail(*_):
        raise SimulationError

    monkeypatch.setattr(attempts, 'MAX_TICKS', 8)
    monkeypatch.setattr(attempts.Cell, 'release_and_prove', fail)
    assert plug_practice.practise(5, saved[0] / 'policy.pt', saved[0] / 'correction.pt') is None


def test_no_part_borrows_its_own_corrections(monkeypatch, capsys):
    monkeypatch.setattr(
        'sys.argv', 'plug_controls.py borrowed out --weights a --correction b --start 0 --count 6'.split()
    )
    with pytest.raises(SystemExit):
        plug_controls.main()
    assert 'its own' in capsys.readouterr().err
