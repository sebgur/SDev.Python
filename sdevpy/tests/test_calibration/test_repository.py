import datetime as dt
import pytest
from sdevpy.calibration import repository as repo_mod
from sdevpy.calibration.repository import CalibrationDataRepository, MIN_DATE
from sdevpy.calibration.dataset import CalibrationDataSet
from sdevpy.pricingcontext import default_calibration_repository
from sdevpy.utilities.datedrepository import DatedRepository

D = dt.datetime


class StubSource:
    """ Yield curves held in memory as {(curve_id, date): curve}; missing ones raise like the file source """
    def __init__(self, curves):
        self.curves = curves
        self.calls = []

    def get_yieldcurve(self, name, date):
        self.calls.append((name, date))
        if (name, date) not in self.curves:
            raise FileNotFoundError(f"{name} on {date}")
        return self.curves[(name, date)]


def make_repo(curves, **kwargs):
    return CalibrationDataRepository(StubSource(curves), **kwargs)


# ---------------------------------------------------------------------------------------------------------------
# get_available_curves
# ---------------------------------------------------------------------------------------------------------------
def test_available_curves_keeps_only_dates_with_every_curve():
    curves = {('SOFR', D(2025, 12, 1)): 's1', ('XCCY', D(2025, 12, 1)): 'x1',
              ('SOFR', D(2025, 12, 2)): 's2',  # XCCY missing: date skipped
              ('SOFR', D(2025, 12, 4)): 's4', ('XCCY', D(2025, 12, 4)): 'x4'}
    res = make_repo(curves).get_available_curves(['SOFR', 'XCCY'], D(2025, 12, 1), D(2025, 12, 5))
    assert list(res) == [D(2025, 12, 1), D(2025, 12, 4)]  # chronological
    assert res[D(2025, 12, 1)] == {'SOFR': 's1', 'XCCY': 'x1'}
    assert res[D(2025, 12, 4)] == {'SOFR': 's4', 'XCCY': 'x4'}


def test_available_curves_bounds_inclusive():
    curves = {('SOFR', D(2025, 12, 1)): 'a', ('SOFR', D(2025, 12, 3)): 'b'}
    res = make_repo(curves).get_available_curves(['SOFR'], D(2025, 12, 1), D(2025, 12, 3))
    assert list(res) == [D(2025, 12, 1), D(2025, 12, 3)]
    assert make_repo(curves).get_available_curves(['SOFR'], D(2025, 12, 3), D(2025, 12, 1)) == {}  # empty range


def test_available_curves_reads_through_the_dataset_cache():
    """ Each date goes through repo[date]: datasets are cached, and a second call does not reload the curves """
    curves = {('SOFR', D(2025, 12, 1)): 'a'}
    repo = make_repo(curves)
    repo.get_available_curves(['SOFR'], D(2025, 12, 1), D(2025, 12, 2))
    n_calls = len(repo.source.calls)
    assert isinstance(repo[D(2025, 12, 1)], CalibrationDataSet)
    repo.get_available_curves(['SOFR'], D(2025, 12, 1), D(2025, 12, 1))
    assert len(repo.source.calls) == n_calls  # found curve cached on the dataset


def test_available_curves_defaults(monkeypatch):
    """ start defaults to the repository's min_date, end to today """
    monkeypatch.setattr(repo_mod.dts, "today", lambda: D(2025, 12, 3))
    curves = {('SOFR', D(2025, 12, 1)): 'a', ('SOFR', D(2025, 12, 3)): 'c', ('SOFR', D(2025, 12, 4)): 'after'}
    repo = make_repo(curves, min_date=D(2025, 11, 30))
    assert list(repo.get_available_curves(['SOFR'])) == [D(2025, 12, 1), D(2025, 12, 3)]
    assert repo.source.calls[0] == ('SOFR', D(2025, 11, 30)) and repo.source.calls[-1] == ('SOFR', D(2025, 12, 3))


def test_available_curves_other_errors_propagate():
    class Broken(StubSource):
        def get_yieldcurve(self, name, date):
            raise ValueError("corrupt file")
    with pytest.raises(ValueError, match="corrupt file"):
        CalibrationDataRepository(Broken({})).get_available_curves(['SOFR'], D(2025, 12, 1), D(2025, 12, 1))


def test_available_curves_on_test_data():
    """ Stored test data: both curves only on 15-Dec-2025 """
    res = default_calibration_repository().get_available_curves(['USD.SOFR.1D', 'JPY.XCCY'],
                                                                D(2025, 12, 12), D(2025, 12, 17))
    assert list(res) == [D(2025, 12, 15)]
    assert set(res[D(2025, 12, 15)]) == {'USD.SOFR.1D', 'JPY.XCCY'}


# ---------------------------------------------------------------------------------------------------------------
# Repository cache (DatedRepository)
# ---------------------------------------------------------------------------------------------------------------
def test_defaults_and_new_dataset():
    repo = make_repo({})
    assert repo.min_date == MIN_DATE == D(1990, 1, 1) and repo.max_datasets is None
    ds = repo[D(2025, 12, 15)]
    assert isinstance(ds, CalibrationDataSet) and ds.date == D(2025, 12, 15) and ds._source is repo.source
    assert repo.get(D(2025, 12, 15)) is ds  # cached


def test_lru_eviction():
    repo = make_repo({}, max_datasets=2)
    d1, d2, d3 = D(2025, 12, 1), D(2025, 12, 2), D(2025, 12, 3)
    ds1, ds2 = repo[d1], repo[d2]
    assert repo[d1] is ds1  # d1 now most recently used
    repo[d3]  # evicts d2, the least recently used
    assert list(repo._datasets) == [d1, d3]
    assert repo[d2] is not ds2  # rebuilt


def test_put_and_invalidate():
    repo = make_repo({})
    bumped = CalibrationDataSet(D(2025, 12, 15), repo.source)
    repo.put(bumped)
    assert repo[D(2025, 12, 15)] is bumped
    repo[D(2025, 12, 16)]
    repo.invalidate(D(2025, 12, 15))
    assert repo[D(2025, 12, 15)] is not bumped
    repo.invalidate(D(2030, 1, 1))  # absent date: no error
    repo.invalidate()
    assert len(repo._datasets) == 0


def test_put_respects_max_datasets():
    repo = make_repo({}, max_datasets=1)
    repo[D(2025, 12, 1)]
    repo.put(CalibrationDataSet(D(2025, 12, 2), repo.source))
    assert list(repo._datasets) == [D(2025, 12, 2)]


def test_base_repository_is_abstract():
    with pytest.raises(NotImplementedError):
        DatedRepository()[D(2025, 12, 15)]
