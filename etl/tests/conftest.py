import pytest

from etf_etl.config import load_config
from helpers import CONFIG_PATH


@pytest.fixture(scope="session")
def cfg():
    return load_config(str(CONFIG_PATH), "dev")
