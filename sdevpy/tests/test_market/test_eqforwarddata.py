import datetime as dt
import json
import numpy as np
import pytest
from sdevpy.market.eq.eqforwarddata import EqForwardData, eqforwarddata_from_file
from sdevpy.utilities import dates as dts


VALDATE = dt.datetime(2025, 12, 15)
EXPIRIES = [dt.datetime(2026, 3, 16), dt.datetime(2026, 12, 15), dt.datetime(2027, 12, 15)]
FWDS = [101.25, 103.5, 106.75]


def make_data(fwds=FWDS, reverse=False, **kwargs):
    pillars = [{'expiry': e, 'forward': f} for e, f in zip(EXPIRIES, fwds, strict=True)]
    return EqForwardData(VALDATE, pillars[::-1] if reverse else pillars, **kwargs)


def test_construction_defaults():
    data = make_data()
    assert data.valdate == VALDATE and data.snapdate == VALDATE and data.name == ''
    assert list(data.expiries) == EXPIRIES
    np.testing.assert_array_equal(data.forwards, FWDS)


def test_pillars_are_sorted_by_expiry():
    data = make_data(reverse=True)
    assert list(data.expiries) == EXPIRIES
    np.testing.assert_array_equal(data.forwards, FWDS)


def test_dump_data_content():
    snap = VALDATE + dt.timedelta(hours=17)
    data = make_data(name='ABC', snapdate=snap).dump_data()
    assert data['name'] == 'ABC'
    assert data['valdate'] == VALDATE.strftime(dts.DATETIME_FORMAT)
    assert data['snapdate'] == snap.strftime(dts.DATETIME_FORMAT)
    assert [p['expiry'] for p in data['pillars']] == [e.strftime(dts.DATE_FORMAT) for e in EXPIRIES]
    assert [p['forward'] for p in data['pillars']] == FWDS


def test_dump_and_reload(tmp_path):
    snap = VALDATE + dt.timedelta(hours=9, minutes=30)
    data = make_data(name='ABC', snapdate=snap)
    file = tmp_path / 'fwd.json'
    data.dump(str(file))
    with open(file) as f:
        assert json.load(f)['name'] == 'ABC'
    loaded = eqforwarddata_from_file(file)
    assert loaded.name == 'ABC' and loaded.valdate == VALDATE and loaded.snapdate == snap
    assert list(loaded.expiries) == EXPIRIES
    np.testing.assert_array_equal(loaded.forwards, FWDS)


@pytest.mark.xfail(strict=True, raises=TypeError,
                   reason="Bug #28: dump_data writes np.int64 forwards, which json cannot serialize")
def test_dump_integer_forwards(tmp_path):
    file = tmp_path / 'fwd.json'
    make_data(fwds=[101, 103, 106]).dump(str(file))
    np.testing.assert_array_equal(eqforwarddata_from_file(file).forwards, [101.0, 103.0, 106.0])
