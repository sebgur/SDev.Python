""" Tests for sdevpy.machinelearning.datasets """
import numpy as np
import pandas as pd
import pytest
from sdevpy.machinelearning import datasets


# ---------------------------------------------------------------------------------------------------------------
# prepare_sets
# ---------------------------------------------------------------------------------------------------------------
def test_prepare_sets_split():
    x = np.arange(20).reshape(10, 2)
    y = np.arange(10).reshape(10, 1) * 10
    train_x, train_y, test_x, test_y = datasets.prepare_sets(x, y, 0.8)
    np.testing.assert_array_equal(train_x, x[:8])
    np.testing.assert_array_equal(train_y, y[:8])
    np.testing.assert_array_equal(test_x, x[8:])
    np.testing.assert_array_equal(test_y, y[8:])


@pytest.mark.parametrize("percent, n_train", [(0.0, 0), (0.25, 1), (0.99, 6), (1.0, 7)])
def test_prepare_sets_train_size_is_floored(percent, n_train):
    x, y = np.zeros((7, 3)), np.zeros(7)
    train_x, train_y, test_x, test_y = datasets.prepare_sets(x, y, percent)
    assert (len(train_x), len(train_y)) == (n_train, n_train)
    assert (len(test_x), len(test_y)) == (7 - n_train, 7 - n_train)


def test_prepare_sets_keeps_order_and_rows_aligned():
    x = np.random.default_rng(0).normal(size=(50, 4))
    y = x.sum(axis=1, keepdims=True)
    train_x, train_y, test_x, test_y = datasets.prepare_sets(x, y, 0.6)
    np.testing.assert_array_equal(np.vstack([train_x, test_x]), x)
    np.testing.assert_allclose(train_y, train_x.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(test_y, test_x.sum(axis=1, keepdims=True))


def test_prepare_sets_size_mismatch():
    with pytest.raises(ValueError, match="Incompatible sizes"):
        datasets.prepare_sets(np.zeros((5, 2)), np.zeros((4, 1)), 0.8)


# ---------------------------------------------------------------------------------------------------------------
# clip_dataframe / shuffle_dataframe
# ---------------------------------------------------------------------------------------------------------------
def test_clip_dataframe():
    df = pd.DataFrame({'a': range(10)}, index=range(100, 110))
    clipped = datasets.clip_dataframe(df, 4)
    pd.testing.assert_frame_equal(clipped, df.iloc[:4])  # First rows by position, labels kept


@pytest.mark.parametrize("size", [10, 11, 1000])
def test_clip_dataframe_no_clip(size):
    df = pd.DataFrame({'a': range(10)})
    assert datasets.clip_dataframe(df, size) is df


def test_clip_dataframe_zero():
    assert datasets.clip_dataframe(pd.DataFrame({'a': range(3)}), 0).empty


def test_shuffle_dataframe_keeps_rows():
    np.random.seed(0)
    df = pd.DataFrame({'a': range(100), 'b': np.arange(100) * 2.0})
    shuffled = datasets.shuffle_dataframe(df)
    assert len(shuffled) == 100
    assert shuffled.a.tolist() != df.a.tolist()
    pd.testing.assert_frame_equal(shuffled.sort_index(), df)  # Same rows, labels travel with them
    np.testing.assert_array_equal(shuffled.b, 2.0 * shuffled.a)


def test_shuffle_dataframe_frac():
    df = pd.DataFrame({'a': range(100)})
    sub = datasets.shuffle_dataframe(df, frac=0.3)
    assert len(sub) == 30 and sub.index.is_unique
    assert set(sub.a) <= set(df.a)


def test_shuffle_dataframe_reproducible_with_global_seed():
    df = pd.DataFrame({'a': range(50)})
    np.random.seed(7)
    a = datasets.shuffle_dataframe(df)
    np.random.seed(7)
    b = datasets.shuffle_dataframe(df)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------------------------------------------
# retrieve_data
# ---------------------------------------------------------------------------------------------------------------
def _write_files(folder, sep='\t', ext='.tsv'):
    """ Three data files plus one with another extension that must be ignored """
    frames = {}
    for n, name in enumerate(['a', 'b', 'c']):
        df = pd.DataFrame({'x': np.arange(5) + 10 * n, 'y': (np.arange(5) + 10 * n) * 2.0})
        df.to_csv(folder / f"{name}{ext}", sep=sep, index=False)
        frames[name] = df
    other_ext = '.csv' if ext == '.tsv' else '.tsv'
    pd.DataFrame({'x': [999], 'y': [999.0]}).to_csv(folder / f"ignored{other_ext}", sep=sep, index=False)
    (folder / "notes.txt").write_text("not data")
    return frames


@pytest.mark.parametrize("sep, ext", [('\t', '.tsv'), (',', '.csv')])
def test_retrieve_data_merges_matching_files(tmp_path, sep, ext):
    _write_files(tmp_path, sep, ext)
    df = datasets.retrieve_data(str(tmp_path), 100, shuffle=False, sep=sep)
    assert len(df) == 15 and list(df.columns) == ['x', 'y']
    assert sorted(df.x) == sorted(list(range(5)) + list(range(10, 15)) + list(range(20, 25)))
    assert 999 not in df.x.values
    np.testing.assert_array_equal(df.y, 2.0 * df.x)


def test_retrieve_data_clips(tmp_path):
    _write_files(tmp_path)
    df = datasets.retrieve_data(str(tmp_path), 7, shuffle=False)
    assert len(df) == 7


def test_retrieve_data_shuffle(tmp_path):
    _write_files(tmp_path)
    np.random.seed(1)
    df = datasets.retrieve_data(str(tmp_path), 100, shuffle=True)
    unshuffled = datasets.retrieve_data(str(tmp_path), 100, shuffle=False)
    assert sorted(df.x) == sorted(unshuffled.x)
    assert df.x.tolist() != unshuffled.x.tolist()
    np.testing.assert_array_equal(df.y, 2.0 * df.x)  # Rows stay intact


def test_retrieve_data_shuffle_then_clip_draws_from_all_files(tmp_path):
    _write_files(tmp_path)
    np.random.seed(3)
    df = datasets.retrieve_data(str(tmp_path), 9, shuffle=True)
    assert len(df) == 9
    assert len(set(df.x // 10)) > 1  # Clipping happens after shuffling, so not just the first file


@pytest.mark.parametrize("sep", ['\t', ','])
def test_retrieve_data_export(tmp_path, sep):
    data = tmp_path / "data"
    data.mkdir()
    ext = '.tsv' if sep == '\t' else '.csv'
    _write_files(data, sep, ext)
    export = tmp_path / f"merged{ext}"
    df = datasets.retrieve_data(str(data), 8, shuffle=False, sep=sep, export_file=str(export))
    reloaded = pd.read_csv(export, sep=sep)
    pd.testing.assert_frame_equal(reloaded, df.reset_index(drop=True))


def test_retrieve_data_no_export_by_default(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_files(data)
    datasets.retrieve_data(str(data), 8, shuffle=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data"]


def test_retrieve_data_empty_folder(tmp_path):
    df = datasets.retrieve_data(str(tmp_path), 10, shuffle=True)
    assert df.empty


def test_retrieve_data_invalid_separator(tmp_path):
    with pytest.raises(ValueError, match="Unknown text file separation"):
        datasets.retrieve_data(str(tmp_path), 10, sep=';')
