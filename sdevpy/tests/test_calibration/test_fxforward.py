import pytest
import datetime as dt
import numpy as np
from sdevpy.calibration.fx.fxforward import FxForwardCurve


class ConstDiscountCurve:
    """ Test double: flat continuously-compounded discount curve """
    def __init__(self, valdate, rate):
        self.valdate = valdate
        self.rate = rate

    def discount(self, date):
        t = (date - self.valdate).days / 365.0
        return np.exp(-self.rate * t)

    def discount_float(self, t):
        return np.exp(-self.rate * t)


class TestFxForwardCurveMath:
    """ Isolates the CIRP math in load_calibrated/value from spot_date()'s calendar logic
        by monkeypatching spot_date() directly -- these pass independently of the
        FxForwardCurve.spot_date() bug noted above. """
    VALDATE = dt.datetime(2025, 8, 12)
    SPOT_DATE = dt.datetime(2025, 8, 14)

    def _make_curve(self, spot, for_rate, dom_rate):
        curve = FxForwardCurve(self.VALDATE, 'EUR', 'USD')
        curve.spot_date = lambda: self.SPOT_DATE
        forcurve = ConstDiscountCurve(self.VALDATE, for_rate)
        domcurve = ConstDiscountCurve(self.VALDATE, dom_rate)
        curve.load_calibrated(spot, forcurve, domcurve)
        return curve

    def test_value_at_spot_date_reproduces_input_spot(self):
        curve = self._make_curve(spot=1.10, for_rate=0.03, dom_rate=0.05)
        assert curve.value(self.SPOT_DATE) == pytest.approx(1.10)

    def test_higher_domestic_rate_gives_higher_forward(self):
        # Covered interest parity: if USD (domestic) rates > EUR (foreign) rates,
        # the EUR/USD forward should trade above spot.
        curve = self._make_curve(spot=1.10, for_rate=0.03, dom_rate=0.05)
        maturity = dt.datetime(2026, 8, 14)
        assert curve.value(maturity) > 1.10

    def test_equal_rates_gives_flat_forward(self):
        curve = self._make_curve(spot=1.10, for_rate=0.04, dom_rate=0.04)
        maturity = dt.datetime(2026, 8, 14)
        assert curve.value(maturity) == pytest.approx(1.10)

    def test_value_float_matches_value_on_dates(self):
        curve = self._make_curve(spot=1.10, for_rate=0.03, dom_rate=0.05)
        dates = [dt.datetime(2026, 2, 12), dt.datetime(2027, 8, 12)]
        times = np.asarray([(d - self.VALDATE).days / 365.0 for d in dates])
        np.testing.assert_allclose(curve.value_float(times), [curve.value(d) for d in dates], rtol=1e-14)
