import os
import csv
import pandas as pd
from io import BytesIO
import zipfile
from unittest.mock import patch, MagicMock
from sdevpy.utilities import filemanager
from sdevpy.utilities import xmlmanager, jsonmanager


def test_check_directory(tmp_path):
    new_dir = tmp_path / "subdir"
    assert not new_dir.exists()
    filemanager.check_directory(str(new_dir))
    assert new_dir.exists()


def test_list_files(tmp_path):
    (tmp_path / "a.tsv").write_text("x")
    (tmp_path / "b.csv").write_text("x")
    result = filemanager.list_files(str(tmp_path))
    assert set(result) == {"a.tsv", "b.csv"}
    # With extension
    (tmp_path / "a.tsv").write_text("x")
    (tmp_path / "b.csv").write_text("x")
    result = filemanager.list_files(str(tmp_path), [".tsv"])
    assert result == ["a.tsv"]
    # No match
    (tmp_path / "a.tsv").write_text("x")
    result = filemanager.list_files(str(tmp_path), [".json"])
    assert result == []


def test_write_csv_creates_file(tmp_path):
    f = str(tmp_path / "out.csv")
    filemanager.write_csv(f)
    assert os.path.exists(f)
    with open(f, newline='', encoding='utf8') as fh:
        rows = list(csv.reader(fh))
    assert rows == [['alpha', 'beta']]


def test_download_unzip(tmp_path):
    # Build an in-memory zip with one file
    buf = BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr("hello.txt", "world")
    buf.seek(0)

    mock_response = MagicMock()
    mock_response.content = buf.read()

    with patch('requests.get', return_value=mock_response):
        filemanager.download_unzip("http://fake/test.zip", str(tmp_path))

    assert (tmp_path / "hello.txt").read_text() == "world"


def test_xmlmanager_roundtrip(tmp_path):
    data = {'alpha': '0.5', 'beta': '1.0', 'label': 'test'}
    xml_file = str(tmp_path / "data.xml")
    xmlmanager.serialize(data, xml_file)
    result = xmlmanager.deserialize(xml_file)
    # xmltodict wraps in a root key; check values are preserved
    root = list(result.values())[0]
    assert root['alpha'] == '0.5'
    assert root['beta'] == '1.0'
    assert root['label'] == 'test'


def test_xmlmanager_custom_root(tmp_path):
    data = {'x': '1'}
    xml_file = str(tmp_path / "data.xml")
    xmlmanager.serialize(data, xml_file, custom_root='MyRoot')
    result = xmlmanager.deserialize(xml_file)
    assert 'MyRoot' in result


def test_xml_to_json(tmp_path):
    data = {'nu': '0.66', 'rho': '0.48'}
    xml_file = str(tmp_path / "data.xml")
    json_file = str(tmp_path / "data.json")
    xmlmanager.serialize(data, xml_file)
    xmlmanager.xml_to_json(xml_file, json_file)
    loaded = jsonmanager.deserialize(json_file)
    root = list(loaded.values())[0]
    assert root['nu'] == '0.66'
    assert root['rho'] == '0.48'


def test_merge_tsv(tmp_path):
    (tmp_path / "a.tsv").write_text("x\ty\n1\t2\n3\t4\n")
    (tmp_path / "b.tsv").write_text("x\ty\n5\t6\n")
    (tmp_path / "c.csv").write_text("x,y\n7,8\n")  # not a .tsv: ignored
    filemanager.merge_tsv(str(tmp_path))
    merged = pd.read_csv(tmp_path / "merged.tsv", sep='\t')
    assert merged.columns.tolist() == ['x', 'y']
    assert sorted(merged['x'].tolist()) == [1, 3, 5]


def test_merge_tsv_replaces_previous_merge(tmp_path, capsys):
    """ An existing merged.tsv is removed first, so it is not merged into itself """
    (tmp_path / "a.tsv").write_text("x\ty\n1\t2\n")
    filemanager.merge_tsv(str(tmp_path))
    filemanager.merge_tsv(str(tmp_path))
    assert "removing file:" in capsys.readouterr().out
    assert pd.read_csv(tmp_path / "merged.tsv", sep='\t')['x'].tolist() == [1]


def test_merge_tsv_shuffle(tmp_path):
    rows = "".join(f"{i}\t{i * i}\n" for i in range(50))
    (tmp_path / "a.tsv").write_text("x\ty\n" + rows)
    filemanager.merge_tsv(str(tmp_path), shuffle=True)
    merged = pd.read_csv(tmp_path / "merged.tsv", sep='\t')
    assert sorted(merged['x'].tolist()) == list(range(50))  # same rows
    assert (merged['y'] == merged['x'] ** 2).all()  # rows kept together
    assert merged['x'].tolist() != list(range(50))  # reordered (1/50! chance of a false failure)


def test_download_unzip_save_file(tmp_path, monkeypatch):
    """ save_file keeps the downloaded zip, under its url name, in the current working directory """
    buf = BytesIO()
    with zipfile.ZipFile(buf, 'w') as zfile:
        zfile.writestr("hello.txt", "world")
    mock_response = MagicMock()
    mock_response.content = buf.getvalue()
    monkeypatch.chdir(tmp_path)
    extract = tmp_path / "extract"
    with patch('requests.get', return_value=mock_response) as get:
        filemanager.download_unzip("http://fake/data/test.zip", str(extract), save_file=True)
    get.assert_called_once_with("http://fake/data/test.zip", timeout=10)
    assert (tmp_path / "test.zip").read_bytes() == buf.getvalue()
    assert (extract / "hello.txt").read_text() == "world"
