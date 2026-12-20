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
    assert msg.split(" | ")[0] in ("PASS", "PASS_WITH_WARNINGS")
    edges = pd.read_csv(tmp_path / "edge_cases.csv", encoding="utf-8-sig")
    assert (edges["결과"] == "거부").all() and not edges["메시지"].str.contains("shape").any()
    pairs = pd.read_csv(tmp_path / "pairs.csv", encoding="utf-8-sig")
    assert len(pairs) == 12
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == msg.split(" | ")[0]
    assert manifest["checked"] + len(manifest["skipped"]) == 80
    assert {"STL.csv", "ACF_PACF.csv", "annual.csv", "diagnostics.csv"} <= set(manifest["outputs"])
    assert manifest["source"] == "sample" and set(manifest["outputs"]) >= {"scores.csv", "paths.csv"}


def test_individual_pair_failure_and_duplicates():
    import run_sample as rs
    pairs = pd.DataFrame({"조합": ["g"]*12, "질환": ["a","b"]*6,
                          "원점": list(range(12)), "MASE": 1., "오류": ""})
    assert rs.result_status(80, pairs) == "PASS"
    assert rs.result_status(79, pairs) == "PASS_WITH_WARNINGS"
    pairs.loc[1,"오류"] = "roots"
    assert rs.result_status(80, pairs) == "PASS_WITH_WARNINGS"
    with pytest.raises(ValueError):
        rs.result_status(80, pd.concat([pairs.iloc[:11], pairs.iloc[:1]]))


def test_failed_run_supersedes_old_result(tmp_path):
    import run_sample as rs
    record = tmp_path/"manifest.json"
    record.write_text('{"status":"PASS"}')
    with pytest.raises(FileNotFoundError):
        rs.main(["--csv", str(tmp_path/"absent.csv"), "--out", str(tmp_path)])
    assert json.loads(record.read_text())["status"] == "FAIL"


def test_report_uses_training_only():
    import run_sample as rs
    m = rs.sample_monthly()
    scores = pd.DataFrame(dict(원점=["2022-08"]*2, 질환=["감기"]*2, 기간=["1년차"]*2,
                               모형=["전년동월","ARX"], MASE=[2., 1.]))
    one = rs.report_tables(m, scores)
    m.loc[m.index[80:], rs.mc.COLS] = 0
    two = rs.report_tables(m, scores)
    for key in ("STL.csv", "ACF_PACF.csv"):
        pd.testing.assert_frame_equal(one[key], two[key])
    assert one["annual.csv"]["개선율(%)"].tolist() == [0, 50]
