"""Offscreen regression for left axes on multi-pane overlays."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd

import finplot as fplt


class OverlayAxisTest(unittest.TestCase):
    def test_overlay_axis_is_in_the_row_of_the_corresponding_price_or_volume_pane(self):
        price, volume = fplt.create_plot(rows=2)
        self.addCleanup(fplt.close)
        index = pd.date_range("2024-01-01", periods=24, name="time")
        bars = pd.DataFrame({
            "open": 100.0, "close": 102.0, "high": 103.0,
            "low": 99.0, "volume": 1200.0,
        }, index=index)
        fplt.candlestick_ochl(bars[["open", "close", "high", "low"]], ax=price)
        fplt.volume_ocv(bars[["open", "close", "volume"]], ax=volume)
        price_overlay = price.overlay(yaxis="linear")
        volume_overlay = volume.overlay(yaxis="linear")
        fplt.plot(bars["close"], ax=price_overlay)
        fplt.plot(bars["volume"], ax=volume_overlay)

        layout = price.vb.win.ci
        self.assertIs(layout.getItem(0, 0), price_overlay.getAxis("left"))
        self.assertIs(layout.getItem(1, 0), volume_overlay.getAxis("left"))

    def test_overlay_axis_uses_custom_layout_row_if_already_placed(self):
        fplt.pg.mkQApp()
        host = fplt.pg.GraphicsLayoutWidget()
        pane = fplt.create_plot_widget(host)
        self.addCleanup(fplt.close)
        host.addItem(pane, row=3, col=2)

        overlay = pane.overlay(yaxis="linear")

        self.assertIs(host.ci.getItem(3, 1), overlay.getAxis("left"))
