"""Check the startup sequence without changing the pytest process's BLAS settings."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@pytest.mark.parametrize("name", ["12_multivariate_comparison", "13_cold_eye", "14_cold_asthma"])
@pytest.mark.parametrize("preloaded", [False, True])
def test_kernel_setup_precedes_imports(name, preloaded):
    notebook = json.loads((ROOT / "notebooks" / (name + ".ipynb")).read_text(encoding="utf-8"))
    source = "".join(next(c["source"] for c in notebook["cells"] if c["cell_type"] == "code"))
    setup, marker, _ = source.partition("from pathlib import Path")
    assert marker
    prelude = """
import os, sys
seen = []
class Watch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ('numpy', 'pandas', 'scipy', 'matplotlib', 'statsmodels'):
            seen.append(fullname)
sys.meta_path.insert(0, Watch())
"""
    if preloaded:
        prelude += "import numpy\nseen.clear()\n"
    else:
        prelude += "sys.modules['threadpoolctl'] = None\n"
    checks = f"""
assert not seen, seen
assert all(os.environ[k] == '1' for k in {KEYS!r})
"""
    if preloaded:
        checks += """
try:
    from threadpoolctl import threadpool_info
except ImportError:
    pass
else:
    for pool in threadpool_info():
        if pool['internal_api'] == 'openblas':
            assert pool['num_threads'] == 1, pool
"""
    subprocess.run(
        [sys.executable, "-c", prelude + setup + checks],
        env={**os.environ, **dict.fromkeys(KEYS, "2")},
        check=True,
        timeout=60,
    )
