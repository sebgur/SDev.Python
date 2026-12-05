import numpy as np
from types import SimpleNamespace
import pandas as pd
import pytest
from sdevpy.utilities import tools
from sdevpy.utilities import jsonmanager as jsm
from sdevpy.utilities import timer


######## isequal ##################################################################################

def test_isequal_float_scalars():
    assert tools.isequal(1.0, 1.0 + 1e-13)

def test_isequal_float_scalars_within_custom_tol():
    assert tools.isequal(1.0, 1.05, tol=0.1)

def test_isequal_float_scalars_outside_tol():
    assert not tools.isequal(1.0, 1.05, tol=1e-6)

def test_isequal_float_scalars_exactly():
    assert tools.isequal(0.0, 0.0)

def test_isequal_float_lists():
    assert tools.isequal([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

def test_isequal_float_lists_within_tol():
    assert tools.isequal([1.0, 2.0], [1.0 + 1e-13, 2.0 - 1e-13])

def test_isequal_float_lists_outside_tol():
    assert not tools.isequal([1.0, 2.0], [1.0, 2.1])

def test_isequal_float_numpy_arrays():
    assert tools.isequal(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

def test_isequal_float_numpy_array_within_tol():
    assert tools.isequal(np.array([1.0, 2.0]), np.array([1.0 + 1e-13, 2.0]))

def test_isequal_int_scalars():
    assert tools.isequal(3, 3)

def test_isequal_int_scalars_not():
    assert not tools.isequal(3, 4)

def test_isequal_int_lists():
    assert tools.isequal([1, 2, 3], [1, 2, 3])

def test_isequal_int_lists_not():
    assert not tools.isequal([1, 2, 3], [1, 2, 4])

def test_isequal_int_numpy_arrays():
    assert tools.isequal(np.array([1, 2]), np.array([1, 2]))

def test_isequal_mixed_int_float():
    assert tools.isequal(1, 1.0)

def test_isequal_mixed_int_float_within_tol():
    assert tools.isequal(1, 1.0 + 1e-13)

def test_isequal_different_lengths_not():
    assert not tools.isequal([1.0, 2.0], [1.0, 2.0, 3.0])

def test_isequal_empty_lists():
    assert tools.isequal([], [])

######## Others ###################################################################################

def test_isiterable():
    test = [tools.isiterable(0.5), tools.isiterable("alpha"),
            tools.isiterable([1, 2]), tools.isiterable(np.asarray([0.1]))]
    ref = [False, True, True, True]
    assert test == ref


def test_json_string_round_trip():
    data = {"user": {"name": "x", "age": 16}, "values": [1.5, None, True]}
    s = jsm.to_string(data)
    assert s == '{"user": {"name": "x", "age": 16}, "values": [1.5, null, true]}'
    assert jsm.from_string(s) == data


def test_pd_read_xls(tmp_path):
    file = tmp_path / "data.xlsx"
    df = pd.DataFrame({"vol": [0.2, 0.25]}, index=pd.Index(["1Y", "2Y"], name="tenor"))
    df.to_excel(file, sheet_name="Vols")
    pd.testing.assert_frame_equal(tools.pd_read_xls(file, "Vols", index_col=0), df)


def test_stopwatch_accumulates_and_clears(monkeypatch):
    clock = iter([10.0, 20.0, 23.0, 30.0, 31.5])
    monkeypatch.setattr(timer, "time", SimpleNamespace(time=lambda: next(clock)))
    sw = timer.Stopwatch("x")
    sw.trigger()
    sw.stop()
    sw.trigger()
    sw.stop()
    assert sw.elapsed() == pytest.approx(4.5)
    sw.clear()
    assert sw.elapsed() == 0.0
