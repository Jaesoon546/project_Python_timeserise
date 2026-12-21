"""저장소에 올리는 실행본 노트북의 실행 결과를 점검한다.

실행 결과는 공용 서버에서 커널 재시작 후 위에서부터 한 번에 실행한 것만 올린다.
서버 작업 경로·계정·접속 정보가 출력에 남아 있으면 공개 저장소에 올리지 않는다.
"""
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOKS = sorted((ROOT / "notebooks").rglob("*.ipynb"))
SECRET = re.compile(r"/var/lib/p3-room|/home/\w+|/root/|\.dbenv|passw(or)?d\s*[=:]|\b\d{1,3}(\.\d{1,3}){3}:\d+", re.I)


def test_only_submission_notebooks():
    names = {p.relative_to(ROOT / "notebooks").as_posix() for p in BOOKS}
    assert names == {
        "10_var_varmax_es.ipynb", "12_multivariate_comparison.ipynb", "13_cold_eye.ipynb", "14_cold_asthma.ipynb",
        *(f"disease_review/{d}담당.ipynb" for d in ("감기", "천식", "눈병", "피부염")),
    }


@pytest.mark.parametrize("path", BOOKS, ids=lambda p: p.stem)
def test_outputs_are_clean_single_run(path):
    cells = [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    counts = [c.get("execution_count") for c in cells]
    if any(counts):
        assert counts == list(range(1, len(cells) + 1)), "커널 재시작 후 위에서부터 한 번에 실행한 결과만 올린다"
    for cell in cells:
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", "오류 출력이 남아 있다"
            text = json.dumps({k: v for k, v in out.items() if k != "data"}, ensure_ascii=False)
            text += json.dumps({k: v for k, v in out.get("data", {}).items() if not k.startswith("image/")}, ensure_ascii=False)
            assert not SECRET.search(text), "서버 경로·접속 정보가 출력에 남아 있다"
