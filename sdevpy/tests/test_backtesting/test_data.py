import sys
import types
import numpy as np
import pandas as pd
import pytest
from sdevpy.backtesting import data


def _prices(n=10):
    idx = pd.bdate_range('2024-01-01', periods=n, name='Date')
    return pd.DataFrame({'Close': np.arange(n, dtype=float) + 100.0, 'Volume': np.arange(n) * 1000}, index=idx)


def test_load_from_file(tmp_path):
    _prices().to_csv(tmp_path / "XYZ.tsv", sep='\t')
    df = data.load_prices("XYZ", tmp_path)
    assert isinstance(df.index, pd.DatetimeIndex)
    pd.testing.assert_frame_equal(df, _prices(), check_freq=False)


def test_load_from_file_slices_inclusive(tmp_path):
    _prices().to_csv(tmp_path / "XYZ.tsv", sep='\t')
    df = data.load_prices("XYZ", str(tmp_path), "2024-01-03", "2024-01-09")
    assert df.index[0] == pd.Timestamp("2024-01-03") and df.index[-1] == pd.Timestamp("2024-01-09")
    assert len(df) == 5


def test_load_from_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_prices("XYZ", tmp_path)


def test_download_flattens_and_caches(tmp_path, monkeypatch):
    """ yfinance (mocked) returns (field, ticker) columns: flattened, saved to a new folder, then read back """
    calls = []

    def download(ticker, start, end, progress):
        calls.append((ticker, start, end, progress))
        df = _prices()
        df.columns = pd.MultiIndex.from_product([df.columns, [ticker]])
        return df

    monkeypatch.setitem(sys.modules, 'yfinance', types.SimpleNamespace(download=download))
    folder = tmp_path / "new" / "eqspot"
    df = data.load_prices("XYZ", folder, "2024-01-01", "2024-01-31", use_cache=False)
    assert calls == [("XYZ", "2024-01-01", "2024-01-31", False)]
    assert df.columns.tolist() == ['Close', 'Volume']
    assert (folder / "XYZ.tsv").exists()
    pd.testing.assert_frame_equal(data.load_prices("XYZ", folder), df, check_freq=False)
