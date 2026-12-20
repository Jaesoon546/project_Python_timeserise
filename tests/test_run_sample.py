"""합성 월별 샘플로 다변량 흐름 전체를 실행하고 자체 검산이 통과하는지 확인한다."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_sample_file_matches_generator():
    import run_sample as rs
    saved = rs.read_monthly(rs.SAMPLE)
    fresh = rs.sample_monthly()
    assert saved.index.equals(fresh.index) and len(saved) == 128
    pd.testing.assert_frame_equal(saved, fresh[saved.columns], check_freq=False, atol=1e-6, check_dtype=False,
                                  check_index_type=False, check_names=False)


@pytest.mark.slow
def test_end_to_end(tmp_path):
    import run_sample as rs
    msg = rs.main(["--out", str(tmp_path)])
    assert msg.startswith("PASS")
    edges = pd.read_csv(tmp_path / "edge_cases.csv", encoding="utf-8-sig")
    assert (edges["결과"] == "거부").all() and not edges["메시지"].str.contains("shape").any()
    pairs = pd.read_csv(tmp_path / "pairs.csv", encoding="utf-8-sig")
    assert len(pairs) == 12
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"] == "sample" and set(manifest["outputs"]) >= {"scores.csv", "paths.csv"}
