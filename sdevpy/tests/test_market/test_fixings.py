""" Tests for sdevpy.market.fixings: interpolation fallback and the csv file tools (on copies in tmp_path) """
import datetime as dt
import shutil
import pandas as pd
import pytest
from sdevpy import datapaths
from sdevpy.market import fixings as fx
from sdevpy.market.fixings import FixingHandler

DATA_FOLDER = datapaths.marketdata_path() / "fixings"
D1, D2, D3 = dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 3), dt.datetime(2025, 1, 7)


@pytest.fixture
def folder(tmp_path):
    """ Copy of the ABC fixings: the file tools rewrite their file in place """
    shutil.copy(DATA_FOLDER / "ABC.csv", tmp_path / "ABC.csv")
    return tmp_path


def write_csv(folder, name, rows):
    pd.DataFrame(rows, columns=["Date", "Value"]).to_csv(folder / f"{name}.csv", index=False)


def test_interpolation_between_fixings():
    """ Missing date: linear in OA date between the neighbouring fixings; exact dates still looked up """
    h = FixingHandler("X", [D3, D1, D2], [70.0, 10.0, 30.0], interpolate=True)
    assert h.oadates == [45658, 45660, 45664]
    assert float(h.value(dt.datetime(2025, 1, 2))) == pytest.approx(20.0, abs=1e-12)
    assert float(h.value(dt.datetime(2025, 1, 4))) == pytest.approx(40.0, abs=1e-12)
    assert h.value(D2) == 30.0
    out = h.value([D1, dt.datetime(2025, 1, 5)])
    assert out[0] == 10.0 and float(out[1]) == pytest.approx(50.0, abs=1e-12)


@pytest.mark.parametrize("date", [dt.datetime(2024, 12, 31), dt.datetime(2025, 1, 8)])
def test_interpolation_no_extrapolation(date):
    h = FixingHandler("X", [D1, D2, D3], [10.0, 30.0, 70.0], interpolate=True)
    with pytest.raises(ValueError, match="Extrapolation not allowed"):
        h.value(date)


def test_no_interpolation_state():
    h = FixingHandler("X", [D1, D2], [10.0, 30.0])
    assert h.oadates is None and h.interp is None
    with pytest.raises(ValueError, match="Fixing not found for X on date 02-Jan-2025 00:00:00"):
        h.value(dt.datetime(2025, 1, 2))
    with pytest.raises(ValueError, match="interpolation not turned on"):
        h.interpolate_values(45659)


def test_fixinghandler_from_file(folder):
    h = fx.fixinghandler("ABC", folder=folder)
    assert h.name == "ABC" and len(h.dates) == 19
    assert h.dates == sorted(h.dates)
    assert h.value(dt.datetime(2025, 11, 17)) == 100.0
    assert h.value(dt.datetime(2025, 12, 12)) == 96.6814


def test_fixinghandler_from_file_interpolated(folder):
    """ 22-Nov-2025 is a Saturday: interpolated between the Friday and Monday fixings """
    h = fx.fixinghandler("ABC", interpolate=True, folder=folder)
    fri, mon = h.value(dt.datetime(2025, 11, 21)), h.value(dt.datetime(2025, 11, 24))
    assert float(h.value(dt.datetime(2025, 11, 22))) == pytest.approx(fri + (mon - fri) / 3, abs=1e-12)


def test_add_fixing_appends(folder):
    fx.add_fixing("ABC", [dt.datetime(2025, 12, 16), dt.datetime(2025, 12, 15)], [97.5, 97.0], folder=folder)
    lines = (folder / "ABC.csv").read_text().splitlines()
    assert lines[-2:] == ["16-Dec-2025,97.5", "15-Dec-2025,97.0"]
    h = fx.fixinghandler("ABC", folder=folder)
    assert len(h.dates) == 21 and h.value(dt.datetime(2025, 12, 16)) == 97.5


@pytest.mark.xfail(strict=True, raises=TypeError, reason="add_fixing passes check to data_file, and calls "
                                                         "check_fixings without the folder")
def test_add_fixing_with_check(folder):
    fx.add_fixing("ABC", [dt.datetime(2025, 11, 1)], [95.0], folder=folder, check=True)
    assert fx.fixinghandler("ABC", folder=folder).dates[0] == dt.datetime(2025, 11, 1)


def test_check_fixings_sorts_in_place(tmp_path):
    write_csv(tmp_path, "S", [["03-Jan-2025", 30.0], ["01-Jan-2025", 10.0], ["02-Jan-2025", 20.0]])
    fx.check_fixings("S", folder=tmp_path)
    assert (tmp_path / "S.csv").read_text().splitlines() == ["Date,Value", "01-Jan-2025,10.0", "02-Jan-2025,20.0",
                                                             "03-Jan-2025,30.0"]
    assert not (tmp_path / "S.dupes.csv").exists()


def test_check_fixings_duplicates(tmp_path):
    rows = [["03-Jan-2025", 30.0], ["01-Jan-2025", 10.0], ["03-Jan-2025", 31.0]]
    write_csv(tmp_path, "S", rows)
    before = (tmp_path / "S.csv").read_text()
    with pytest.raises(ValueError, match="Duplicates found"):
        fx.check_fixings("S", folder=tmp_path)
    dupes = pd.read_csv(tmp_path / "S.dupes.csv")
    assert dupes["Value"].tolist() == [30.0, 31.0]  # both rows of the duplicated date
    assert (tmp_path / "S.csv").read_text() == before  # file not rewritten
