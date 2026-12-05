import pytest
import datetime as dt
from sdevpy.conventions import fxconventions
from sdevpy.conventions.fxdates import fx_spot_lag, fx_spot_date, fx_pillar_date


def test_parse_fx_pair():
    assert fxconventions.parse_fx_pair('EURUSD') == ('EUR', 'USD')


def test_use_conventional_pair():
    # EUR is in USD_IS_QUOTE -> EUR/USD
    assert fxconventions.usd_conventional_pair('EUR') == ('EUR', 'USD')
    # JPY is not in USD_IS_QUOTE -> USD/JPY
    assert fxconventions.usd_conventional_pair('JPY') == ('USD', 'JPY')


def test_is_inverted_quote():
    assert fxconventions.is_inverted_quote('EUR') is False
    assert fxconventions.is_inverted_quote('JPY') is True

    # is_inverted_quote should always agree with usd_conventional_pair's own answer
    for ccy in ['EUR', 'GBP', 'JPY', 'CHF', 'CAD', 'MXN', 'ZAR']:
        forccy, _ = fxconventions.usd_conventional_pair(ccy)
        assert fxconventions.is_inverted_quote(ccy) == (forccy == 'USD')


def test_fx_spot_lag():
    assert fx_spot_lag('EUR', 'USD') == 2
    assert fx_spot_lag('USD', 'CAD') == 1
    assert fx_spot_lag('USD', 'CAD') == fx_spot_lag('CAD', 'USD')


class TestFxSpotDate:
    VALDATE = dt.datetime(2025, 8, 12)  # a Tuesday

    def test_same_currency_raises(self):
        with pytest.raises(ValueError):
            fx_spot_date(self.VALDATE, 'EUR', 'EUR')

    def test_usd_pair_two_day_lag(self):
        # Tue -> Thu, no weekend/holiday in the way
        assert fx_spot_date(self.VALDATE, 'EUR', 'USD') == dt.datetime(2025, 8, 14)

    def test_usd_cad_one_day_lag(self):
        print(fx_spot_date(self.VALDATE, 'USD', 'CAD'))
        assert fx_spot_date(self.VALDATE, 'USD', 'CAD') == dt.datetime(2025, 8, 13)

    def test_cross_pair_matches_usd_pair_lag(self):
        # Neither leg is USD, but same total lag as a direct USD pair with no holidays in play
        assert fx_spot_date(self.VALDATE, 'EUR', 'GBP') == dt.datetime(2025, 8, 14)


class TestIsSpotDeltaTenor:
    @pytest.mark.parametrize("tenor", ['ON', 'TN', 'SN', '1W', '1M', '9M', '1Y'])
    def test_tenors_at_or_before_one_year_are_spot_delta(self, tenor):
        assert fxconventions.is_spot_delta_tenor(tenor) is True

    @pytest.mark.parametrize("tenor", ['13M', '18M', '2Y', '2Y6M'])
    def test_tenors_beyond_one_year_are_forward_delta(self, tenor):
        assert fxconventions.is_spot_delta_tenor(tenor) is False

    def test_custom_cutoff(self):
        assert fxconventions.is_spot_delta_tenor('9M', cutoff='6M') is False
        assert fxconventions.is_spot_delta_tenor('3M', cutoff='6M') is True


################## Error paths ######################################################################
def test_parse_fx_pair_wrong_length_raises():
    with pytest.raises(ValueError, match="Expected a 6-letter FX pair name"):
        fxconventions.parse_fx_pair('EURUSDX')


def test_usd_conventional_pair_for_usd_raises():
    with pytest.raises(ValueError, match="Requested USD conventional pair for USD"):
        fxconventions.usd_conventional_pair('USD')


def test_premium_currency_unranked_raises():
    with pytest.raises(ValueError, match="Cannot determine premium currency"):
        fxconventions.premium_currency('XAA', 'XBB')


def test_conventional_pair_name_identical_raises():
    with pytest.raises(ValueError, match="Two identical currencies"):
        fxconventions.conventional_pair_name('EUR', 'EUR')


def test_conventional_pair_name_two_unranked_raises():
    with pytest.raises(ValueError, match="not yet verified"):
        fxconventions.conventional_pair_name('XAA', 'XBB')


@pytest.mark.parametrize("ccy1, ccy2, ref", [('XAA', 'JPY', ('XAA', 'JPY')), ('JPY', 'XAA', ('XAA', 'JPY')),
                                             ('XAA', 'USD', ('USD', 'XAA')), ('EUR', 'GBP', ('EUR', 'GBP'))])
def test_conventional_pair_name_with_unranked(ccy1, ccy2, ref):
    # Unranked currencies lose to the senior tiers and beat the junior tiers
    assert fxconventions.conventional_pair_name(ccy1, ccy2) == ref


################## FX pillar dates ##################################################################
@pytest.mark.parametrize("tenor, ref", [('ON', dt.datetime(2026, 3, 9)), ('tn', dt.datetime(2026, 3, 10)),
                                        ('SN', dt.datetime(2026, 3, 11))])
def test_fx_pillar_date_short_tenors_off_valdate(tenor, ref):
    # Friday valdate: ON/TN/SN are T+1/T+2/T+3 business days, not rolled off spot
    assert fx_pillar_date(dt.datetime(2026, 3, 6), tenor, 'EUR', 'USD') == ref


@pytest.mark.parametrize("tenor, ref", [('1M', dt.datetime(2026, 3, 31)), ('2M', dt.datetime(2026, 4, 30)),
                                        ('1Y', dt.datetime(2027, 2, 26)), ('1W', dt.datetime(2026, 3, 6))])
def test_fx_pillar_date_end_of_month_rule(tenor, ref):
    # Spot 27-Feb-2026 is the last business day of February: month/year tenors roll to month end, weeks do not
    valdate = dt.datetime(2026, 2, 25)
    assert fx_spot_date(valdate, 'EUR', 'USD') == dt.datetime(2026, 2, 27)
    assert fx_pillar_date(valdate, tenor, 'EUR', 'USD') == ref
