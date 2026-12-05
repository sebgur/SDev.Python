""" Tests for sdevpy.market.eq.eqvoldata """
import datetime as dt
import numpy as np
import pytest
from sdevpy.utilities import dates
from sdevpy.utilities import jsonmanager as jsm
from sdevpy.market.eq.eqvoldata import EqVolData, eqvoldata_from_file


VALDATE = dt.datetime(2025, 3, 14, 16, 30, 0)
SNAPDATE = dt.datetime(2025, 3, 14, 17, 0, 0)


def _sections():
    """ Deliberately unsorted by expiry """
    return [
        {'expiry': dt.datetime(2026, 3, 20), 'strikes': [80.0, 100.0, 120.0], 'vols': [0.25, 0.20, 0.18]},
        {'expiry': dt.datetime(2025, 6, 20), 'strikes': [90.0, 100.0], 'vols': [0.24, 0.21]},
        {'expiry': dt.datetime(2025, 9, 19), 'strikes': [85.0, 100.0, 115.0, 130.0], 'vols': [0.26, 0.22, 0.2, 0.19]},
    ]


def _data(**kwargs):
    return EqVolData(VALDATE, _sections(), name='ABC', snapdate=SNAPDATE, strike_input_type='Absolute', **kwargs)


def test_init_sorts_by_expiry():
    data = _data()
    assert list(data.expiries) == [dt.datetime(2025, 6, 20), dt.datetime(2025, 9, 19), dt.datetime(2026, 3, 20)]
    np.testing.assert_array_equal(data.input_strikes[0], [90.0, 100.0])
    np.testing.assert_array_equal(data.vols[1], [0.26, 0.22, 0.2, 0.19])
    np.testing.assert_array_equal(data.vols[2], [0.25, 0.20, 0.18])
    assert all(isinstance(k, np.ndarray) for k in data.input_strikes)


def test_init_attributes():
    data = _data()
    assert (data.valdate, data.snapdate, data.name) == (VALDATE, SNAPDATE, 'ABC')
    assert data.strike_input_type == 'absolute'  # Lower-cased


def test_init_defaults():
    data = EqVolData(VALDATE, _sections())
    assert data.name == '' and data.snapdate == VALDATE and data.strike_input_type == 'absolute'


def test_init_empty_sections():
    data = EqVolData(VALDATE, [])
    assert len(data.expiries) == 0 and data.vols == [] and data.input_strikes == []


def test_init_size_mismatch():
    sections = _sections()
    sections[0]['vols'] = [0.2, 0.2]
    with pytest.raises(ValueError, match="Mismatch in sizes between strikes and vols on section index 2"):
        EqVolData(VALDATE, sections)  # Index after sorting: the 2026 section is last


def test_dump_data():
    out = _data().dump_data()
    assert out['name'] == 'ABC'
    assert out['valdate'] == '14-Mar-2025 16:30:00'
    assert out['snapdate'] == '14-Mar-2025 17:00:00'
    assert out['strike_input_type'] == 'absolute'
    assert [s['expiry'] for s in out['sections']] == ['20-Jun-2025', '19-Sep-2025', '20-Mar-2026']
    assert out['sections'][0] == {'expiry': '20-Jun-2025', 'strikes': [90.0, 100.0], 'vols': [0.24, 0.21]}
    assert all(isinstance(s['strikes'], list) for s in out['sections'])


def test_dump_and_load_roundtrip(tmp_path):
    file = tmp_path / "eqvol.json"
    original = _data()
    original.dump(file)
    assert jsm.deserialize(file) == original.dump_data()

    loaded = eqvoldata_from_file(file)
    assert (loaded.name, loaded.valdate, loaded.snapdate) == ('ABC', VALDATE, SNAPDATE)
    assert loaded.strike_input_type == 'absolute'
    assert list(loaded.expiries) == list(original.expiries)
    for a, b in zip(loaded.input_strikes, original.input_strikes, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(loaded.vols, original.vols, strict=True):
        np.testing.assert_array_equal(a, b)


def test_dump_indent(tmp_path):
    file = tmp_path / "eqvol.json"
    _data().dump(file, indent=4)
    assert '\n    "name"' in file.read_text()


def test_load_sorts_unsorted_file(tmp_path):
    file = tmp_path / "eqvol.json"
    content = _data().dump_data()
    content['sections'] = content['sections'][::-1]
    jsm.serialize(content, file)
    loaded = eqvoldata_from_file(file)
    assert list(loaded.expiries) == sorted(loaded.expiries)


def test_load_date_format_matches_constants(tmp_path):
    file = tmp_path / "eqvol.json"
    _data().dump(file)
    raw = jsm.deserialize(file)
    dt.datetime.strptime(raw['valdate'], dates.DATETIME_FORMAT)
    dt.datetime.strptime(raw['sections'][0]['expiry'], dates.DATE_FORMAT)


@pytest.mark.xfail(strict=True, reason="eqvoldata_from_file passes strike_input_type=None when the key is "
                   "missing, so the constructor's default is bypassed and None.lower() raises")
def test_load_without_strike_input_type(tmp_path):
    file = tmp_path / "eqvol.json"
    content = _data().dump_data()
    del content['strike_input_type']
    jsm.serialize(content, file)
    assert eqvoldata_from_file(file).strike_input_type == 'absolute'


def test_pretty_print(capsys):
    _data().pretty_print(n_digits=2)
    out = capsys.readouterr().out
    assert "Name: ABC" in out
    assert "Valuation date: 14-Mar-2025" in out
    assert "Snap date: 14-Mar-2025 17:00:00" in out
    assert "Strike input type: absolute" in out
    assert "Number of expiries: 3" in out
    assert "Expiry 1/3: 20-Jun-2025" in out and "Expiry 3/3: 20-Mar-2026" in out
    assert "Vols [0.24 0.21]" in out
