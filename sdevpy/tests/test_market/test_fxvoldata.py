""" Tests for sdevpy.market.fx.fxvoldata """
import datetime as dt
import numpy as np
import pytest
from sdevpy.utilities import jsonmanager as jsm
from sdevpy.market.fx.fxvoldata import FxVolData, fxvoldata_from_file


VALDATE = dt.datetime(2025, 3, 14, 16, 30, 0)
SNAPDATE = dt.datetime(2025, 3, 14, 17, 0, 0)


def _sections():
    """ Deliberately unsorted by tenor, mixing units (W/M/Y) and a special tenor (ON) """
    return [
        {'tenor': '1Y', 'atm_vol': 0.105, 'deltas': [0.25, 0.10], 'rr': [-0.010, -0.020], 'bf': [0.003, 0.009]},
        {'tenor': '1W', 'atm_vol': 0.080, 'deltas': [0.25], 'rr': [-0.004], 'bf': [0.001]},
        {'tenor': '18M', 'atm_vol': 0.110, 'deltas': [0.25, 0.10], 'rr': [-0.012, -0.024], 'bf': [0.004, 0.010]},
        {'tenor': 'ON', 'atm_vol': 0.070, 'deltas': [0.25], 'rr': [-0.002], 'bf': [0.0005]},
        {'tenor': '3M', 'atm_vol': 0.095, 'deltas': [0.25, 0.10], 'rr': [-0.008, -0.015], 'bf': [0.002, 0.007]},
    ]


def _data(**kwargs):
    return FxVolData(VALDATE, _sections(), name='EURUSD', snapdate=SNAPDATE, market_strangle_quote=True,
                     spot_delta_cutoff='2Y', **kwargs)


def test_init_sorts_by_tenor():
    data = _data()
    assert data.tenors.tolist() == ['ON', '1W', '3M', '1Y', '18M']
    np.testing.assert_array_equal(data.atm_vols, [0.070, 0.080, 0.095, 0.105, 0.110])
    np.testing.assert_array_equal(data.rr[2], [-0.008, -0.015])
    np.testing.assert_array_equal(data.bf[4], [0.004, 0.010])
    assert data.atm_vols.dtype == float and all(d.dtype == float for d in data.deltas)


def test_init_attributes_and_defaults():
    data = _data()
    assert (data.valdate, data.snapdate, data.name) == (VALDATE, SNAPDATE, 'EURUSD')
    assert data.market_strangle_quote is True and data.spot_delta_cutoff == '2Y'

    default = FxVolData(VALDATE, _sections())
    assert default.snapdate == VALDATE and default.name == ''
    assert default.market_strangle_quote is False and default.spot_delta_cutoff == '1Y'


def test_init_integer_inputs_become_float():
    sections = [{'tenor': '1M', 'atm_vol': 1, 'deltas': [25], 'rr': [0], 'bf': [1]}]
    data = FxVolData(VALDATE, sections)
    assert data.atm_vols.dtype == float and data.deltas[0].dtype == float


@pytest.mark.parametrize("field", ['deltas', 'rr', 'bf'])
def test_init_size_mismatch(field):
    sections = _sections()
    sections[0][field] = sections[0][field] + [0.5]  # '1Y' section, index 3 after sorting
    with pytest.raises(ValueError, match="Mismatch in sizes between deltas, rr and bf on section index 3"):
        FxVolData(VALDATE, sections)


def test_init_invalid_tenor():
    sections = _sections()
    sections[0]['tenor'] = 'XX'
    with pytest.raises(ValueError, match="Invalid tenor"):
        FxVolData(VALDATE, sections)


def test_wings_at():
    atm, deltas, rr, bf = _data().wings_at(2)
    assert atm == 0.095
    np.testing.assert_array_equal(deltas, [0.25, 0.10])
    np.testing.assert_array_equal(rr, [-0.008, -0.015])
    np.testing.assert_array_equal(bf, [0.002, 0.007])


def test_dump_data():
    out = _data().dump_data()
    assert out['name'] == 'EURUSD'
    assert out['valdate'] == '14-Mar-2025 16:30:00'
    assert out['snapdate'] == '14-Mar-2025 17:00:00'
    assert out['market_strangle_quote'] is True and out['spot_delta_cutoff'] == '2Y'
    assert [s['tenor'] for s in out['sections']] == ['ON', '1W', '3M', '1Y', '18M']
    assert out['sections'][2] == {'tenor': '3M', 'atm_vol': 0.095, 'deltas': [0.25, 0.10],
                                  'rr': [-0.008, -0.015], 'bf': [0.002, 0.007]}
    assert type(out['sections'][0]['atm_vol']) is float


def test_dump_and_load_roundtrip(tmp_path):
    file = tmp_path / "fxvol.json"
    original = _data()
    original.dump(file)
    assert jsm.deserialize(file) == original.dump_data()

    loaded = fxvoldata_from_file(file)
    assert (loaded.name, loaded.valdate, loaded.snapdate) == ('EURUSD', VALDATE, SNAPDATE)
    assert loaded.market_strangle_quote is True and loaded.spot_delta_cutoff == '2Y'
    assert loaded.tenors.tolist() == original.tenors.tolist()
    np.testing.assert_array_equal(loaded.atm_vols, original.atm_vols)
    for name in ('deltas', 'rr', 'bf'):
        for a, b in zip(getattr(loaded, name), getattr(original, name), strict=True):
            np.testing.assert_array_equal(a, b)


def test_load_defaults_for_optional_fields(tmp_path):
    file = tmp_path / "fxvol.json"
    content = _data().dump_data()
    del content['market_strangle_quote']
    del content['spot_delta_cutoff']
    jsm.serialize(content, file)
    loaded = fxvoldata_from_file(file)
    assert loaded.market_strangle_quote is False and loaded.spot_delta_cutoff == '1Y'


def test_dump_indent(tmp_path):
    file = tmp_path / "fxvol.json"
    _data().dump(file, indent=4)
    assert '\n    "name"' in file.read_text()


def test_pretty_print(capsys):
    _data().pretty_print(n_digits=3)
    out = capsys.readouterr().out
    assert "Name: EURUSD" in out
    assert "Valuation date: 14-Mar-2025 16:30:00" in out
    assert "Market strangle quote: True" in out
    assert "Number of expiries: 5" in out
    assert "Expiry 1/5: ON" in out and "Expiry 5/5: 18M" in out
    assert "ATM vol: 0.095" in out
    assert "RR       [-0.008 -0.015]" in out
