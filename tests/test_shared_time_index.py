"""Headless regression for plots sharing an index-based time axis."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd

import finplot as fplt


class SharedTimeIndexTest(unittest.TestCase):
    def test_interior_timestamps_move_existing_markers_to_the_correct_bars(self):
        times = pd.date_range("2024-01-01", periods=20, freq="2min", name="time")
        bars = pd.DataFrame(
            {"open": 100.0, "close": 101.0, "high": 102.0, "low": 99.0}, index=times
        )

        ax = fplt.create_plot()
        self.addCleanup(fplt.close)
        fplt.candlestick_ochl(bars, ax=ax)
        markers = pd.DataFrame({"marker": [100.0, 101.0, 102.0]}, index=times[[4, 7, 8]])
        original = fplt.plot(markers, ax=ax, style="o")

        def rendered_indices(item):
            x, y = item.getOriginalDataset()
            return list(x[pd.notna(y)])

        self.assertEqual(rendered_indices(original), [4, 7, 8])
        # Only one timestamp is new; it falls inside the existing axis.
        overlay = pd.DataFrame(
            {"other": [105.0, 106.0, 107.0]},
            index=pd.DatetimeIndex([times[2], pd.Timestamp("2024-01-01 00:05:00"), times[3]], name="time"),
        )
        fplt.plot(overlay, ax=ax, style="o")
        replotted = fplt.plot(markers, ax=ax, style="o")
        self.assertEqual(rendered_indices(replotted), [5, 8, 9])
        self.assertEqual(rendered_indices(original), rendered_indices(replotted))
