import unittest

import finplot as fplt
from pyqtgraph.Qt import QtWidgets


class DynamicLegendTest(unittest.TestCase):
    def test_legend_expands_and_contracts_with_rich_text(self):
        ax = fplt.create_plot('Dynamic legend')
        label = fplt.add_legend('<b>O:</b> 1.25', ax=ax)
        fplt.add_legend('Other legend row', ax=ax)
        fplt.show(qt_exec=False)
        app = QtWidgets.QApplication.instance()
        self.addCleanup(ax.vb.win.close)

        def settle_width():
            for _ in range(5):
                app.processEvents()
            return ax.legend.width()

        original = settle_width()
        label.setText('<b>O:</b> 12345.12 C: 12255.12 H: 12456.78 L: 11999.99')
        self.assertGreater(settle_width(), original + 30)
        label.setText('<b>O:</b> 1.25')
        self.assertAlmostEqual(settle_width(), original, delta=1)


if __name__ == '__main__':
    unittest.main()
