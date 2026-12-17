import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


@pytest.fixture(scope="session")
def fake_df():
    from synthetic import make_synthetic
    return make_synthetic()


@pytest.fixture(scope="session")
def fake_csv(tmp_path_factory, fake_df):
    path = tmp_path_factory.mktemp("data") / "synthetic_nhis.csv"
    fake_df.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)
