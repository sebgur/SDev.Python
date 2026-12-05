""" Tests for sdevpy.utilities.clipboard (pyperclip.copy stubbed: the real clipboard is never touched) """
import numpy as np
import pytest
from sdevpy.utilities import clipboard


@pytest.fixture
def copied(monkeypatch):
    """ Captures what would be sent to the clipboard """
    calls = []
    monkeypatch.setattr(clipboard.pyperclip, "copy", calls.append)
    return calls


def test_concat_1dlist():
    assert clipboard.concat_1dlist(['a', 'b', 'c']) == "a\nb\nc"
    assert clipboard.concat_1dlist([1, 2.5, None], sep=',') == "1,2.5,None"
    assert clipboard.concat_1dlist([]) == ""
    assert clipboard.concat_1dlist(np.array([0.5, 1.0])) == "0.5\n1.0"


def test_concat_2dlist():
    """ Excel layout: columns tab-separated, rows newline-separated """
    assert clipboard.concat_2dlist([[1, 2, 3], [4, 5, 6]]) == "1\t2\t3\n4\t5\t6"
    assert clipboard.concat_2dlist([['a', 'b'], ['c', 'd']], sep=';') == "a;b\nc;d"
    assert clipboard.concat_2dlist([[1], [2]]) == "1\n2"
    assert clipboard.concat_2dlist([]) == ""


def test_concat_2dlist_numpy():
    assert clipboard.concat_2dlist(np.array([[1.0, 2.0], [3.0, 4.0]])) == "1.0\t2.0\n3.0\t4.0"


def test_export1d(copied):
    clipboard.export1d(['aer', 'b', 'c'])
    assert copied == ["aer\nb\nc"]


def test_export2d(copied):
    clipboard.export2d([[1, 2], [3, 4]])
    clipboard.export2d([[1, 2], [3, 4]], sep=',')
    assert copied == ["1\t2\n3\t4", "1,2\n3,4"]
