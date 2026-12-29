import numpy as np
import plug_compare
import pytest


def part(seed, report='done', holds=True):
    return dict(seed=seed, error_scale=[2.0], report=report, holds=holds)


def test_gain_and_its_source():
    old = [part(0), part(1, 'guard', True), part(2, 'timeout', False), part(3, 'done', False)]
    new = [part(0, 'timeout', False), part(1), part(2), part(3, 'done', False)]
    result = plug_compare.compare(old, [new, old])
    assert result['gain'] == pytest.approx(12.5) and result['gain_per_run'] == pytest.approx([25.0, 0.0])
    assert result['moved'] == pytest.approx(
        {'completed -> timeout': 12.5, 'guard, but in -> completed': 12.5, 'timeout -> completed': 12.5}
    )


def test_interval_matches_the_normal_reference():
    gain = np.r_[np.ones(120), -np.ones(80), np.zeros(1800)]
    low, high = plug_compare.interval(gain)
    half = 196 * gain.std() / 2000**0.5
    assert (low, high) == pytest.approx((2.0 - half, 2.0 + half), abs=0.08)


@pytest.mark.parametrize('other', [part(1), dict(part(0), shift='friction'), dict(part(0), error_scale=[1.0])])
def test_different_parts_or_physics_are_refused(other):
    with pytest.raises(AssertionError, match='different parts or physics'):
        plug_compare.compare([part(0)], [[other]])
