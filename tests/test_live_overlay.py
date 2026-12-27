"""Headless regression for live plots sharing one time axis."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd

import finplot as fplt


class LiveOverlayTest(unittest.TestCase):
    def test_updating_sparse_scatter_keeps_candlestick_history(self):
        data = pd.DataFrame(
            {"open": 100.0, "close": 101.0, "high": 102.0, "low": 99.0},
            index=pd.date_range("2024-01-01", periods=120, name="time"),
        )
        ax = fplt.create_plot()
        self.addCleanup(fplt.close)
        candles = fplt.candlestick_ochl(data, ax=ax)
        scatter = fplt.live()
        scatter.plot(data.iloc[87:90][["low"]], ax=ax, style="o")

        before = candles.datasrc.df.loc[:, ["time", "open", "close", "high", "low"]].copy()
        new_scatter = data.iloc[90:93][["low"]] - 1
        scatter.plot(new_scatter, gfx=True)

        after = candles.datasrc.df.loc[:, before.columns]
        pd.testing.assert_frame_equal(after, before)
        self.assertEqual(scatter.item.datasrc.y.dropna().index.tolist(), [90, 91, 92])
        self.assertEqual(scatter.item.datasrc.y.dropna().tolist(), [98.0] * 3)

        # The primary series may still move its own window, even with the overlay.
        candles.update_data(data.iloc[-20:], gfx=True)
        self.assertEqual(len(candles.datasrc.df), 20)
