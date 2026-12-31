"""subcap_calibrate: percentile must not crash on a one-submission pass.

statistics.quantiles needs at least two data points, so a profile pass
that yielded a single submission (a degenerate short decode, or a
profile file that flushed only once) raised StatisticsError inside
report() and killed the whole budget summary. A single value is its own
percentile; an empty list still reports 0.0.
"""
import pytest

from scripts.subcap_calibrate import percentile


def test_empty_list_reports_zero():
    assert percentile([], 50) == 0.0


def test_single_value_is_its_own_percentile():
    assert percentile([4.25], 50) == 4.25
    assert percentile([4.25], 95) == 4.25
    assert percentile([4.25], 99) == 4.25


def test_two_or_more_values_still_use_quantiles():
    vals = [1.0, 2.0, 3.0, 4.0]
    assert percentile(vals, 50) == pytest.approx(2.5)
    assert percentile(vals, 99) == pytest.approx(3.97)
