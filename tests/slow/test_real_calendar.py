"""Pre-specified exchange closures must be absent from all ETF observation calendars."""

import pytest

from aatc.config import load_protocol
from aatc.data.calendar import required_closures

pytestmark = pytest.mark.slow


def test_required_closures_absent(real_snapshot):
    config = load_protocol()
    for closure in required_closures(config.data.start, config.data.cutoff):
        assert closure not in real_snapshot.calendar
