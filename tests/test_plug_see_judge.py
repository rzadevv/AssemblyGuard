import numpy as np
import pytest
from plug_see_judge import compare


def test_a_claim_needs_a_clear_gain_every_network_and_few_false_reports():
    seeds, parts = list(range(400)), np.arange(400)
    none = np.zeros((3, 400), bool)
    better, worse = np.tile(parts >= 8, (3, 1)), np.tile(parts >= 60, (3, 1))
    found = compare((seeds, better, none), (seeds, worse, none), 500)
    assert found['stands'] and found['points'] == pytest.approx(13.0) and found['low'] < 13.0 < found['high']
    assert compare((seeds, better, none), (seeds, worse[:1], none[:1]), 500)['points'] == pytest.approx(13.0)
    assert not compare((seeds, worse, none), (seeds, worse, none), 500)['stands']
    one_lags = better.copy()
    one_lags[2] = parts >= 61
    assert not compare((seeds, one_lags, none), (seeds, worse, none), 500)['stands']
    assert not compare((seeds, better, ~better), (seeds, worse, none), 500)['stands']
    with pytest.raises(AssertionError):
        compare((seeds[::-1], better, none), (seeds, worse, none), 500)
