from sdevpy.datapaths import (root_path, marketdata_path, calibdata_path, # noqa: F401
                              staticdata_path, dataset_path)


TF_TEST_FILES = {"test_keras.py"}  # TensorFlow/Keras tests, opt-in with --run-tf


def pytest_addoption(parser):
    parser.addoption("--run-tf", action="store_true", default=False,
                     help="also run the TensorFlow/Keras tests (skipped by default)")


def pytest_ignore_collect(collection_path, config):
    if collection_path.name in TF_TEST_FILES and not config.getoption("--run-tf"):
        return True
    return None
