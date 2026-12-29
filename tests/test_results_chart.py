import xml.etree.ElementTree as ElementTree

import pytest
from results_chart import after_looking, chart, without_camera


def test_chart_shows_the_published_shares():
    assert after_looking()['straight'][3] == pytest.approx(63.3, abs=0.05)  # 1.5 to 2 mm, see docs/results.md
    assert without_camera()['original'][-1] == pytest.approx(30.1)
    ElementTree.fromstring(chart())
