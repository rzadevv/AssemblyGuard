import json

import plug_chart
import pytest


def test_completion_counts_only_parts_that_were_reported_and_hold(tmp_path):
    rows = [dict(report='done', holds=True)] * 8 + [
        dict(report='done', holds=False),
        dict(report='timeout', holds=True),
    ]
    (tmp_path / 'outcomes.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    # Wilson interval for 8 of 10
    assert plug_chart.completed(tmp_path) == pytest.approx((80.0, 49.02, 94.33), abs=0.01)


def test_labels_keep_their_distance():
    assert plug_chart.spread([10.0, 12.0, 200.0]) == [10.0, 46.0, 200.0]
