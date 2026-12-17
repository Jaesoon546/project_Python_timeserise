"""템플릿 노트북을 질환 하나에 대해 처음부터 끝까지 실행한다 (재현성 확인·일괄 실행용).

예) python scripts/run_notebook.py --disease 감기
    python scripts/run_notebook.py --disease 눈병 --csv NHIS_national_ready.csv

실행된 노트북은 results/<slug>/<slug>_template_run.ipynb 로 저장되며, 원본 템플릿과
본인 분석 노트북은 건드리지 않는다.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import nbformat
from nbclient import NotebookClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import nhis_ts as nt  # noqa: E402

TEMPLATE = os.path.join(ROOT, "notebooks", "00_template.ipynb")


def inject_settings(nb, disease: str, csv: str | None) -> None:
    """첫 코드 셀의 DISEASE / LOCAL_CSV 값만 바꾼다. 해당 줄이 없으면 ValueError."""
    cell = next(c for c in nb.cells if c.cell_type == "code")
    src, n1 = re.subn(r'^DISEASE = ".*?"', f'DISEASE = "{disease}"', cell.source, count=1, flags=re.M)
    if n1 != 1:
        raise ValueError("템플릿 첫 코드 셀에서 DISEASE 줄을 찾지 못함")
    if csv:
        src, n2 = re.subn(r"^LOCAL_CSV = .*?(\s+#.*)?$", f"LOCAL_CSV = {os.path.abspath(csv)!r}", src,
                          count=1, flags=re.M)
        if n2 != 1:
            raise ValueError("템플릿 첫 코드 셀에서 LOCAL_CSV 줄을 찾지 못함")
    cell.source = src


def run(disease: str, csv: str | None = None, results: str | None = None, timeout: int = 1800) -> str:
    info = nt.disease_info(disease)                 # 잘못된 질환명이면 ValueError
    if csv and not os.path.exists(csv):
        raise FileNotFoundError(csv)
    results = os.path.abspath(results or os.path.join(ROOT, "results"))
    os.environ["NHIS_RESULTS"] = results            # 커널이 이 값을 물려받는다
    nb = nbformat.read(TEMPLATE, as_version=4)
    inject_settings(nb, disease, csv)
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": os.path.join(ROOT, "notebooks")}}).execute()
    out_dir = os.path.join(results, info["slug"])
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{info['slug']}_template_run.ipynb")
    nbformat.write(nb, out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--disease", required=True, choices=list(nt.DISEASES))
    ap.add_argument("--csv", help="서버 밖에서 실행할 때 NHIS_national_ready.csv 경로")
    ap.add_argument("--results", help="결과 폴더 (기본: 저장소 results/)")
    ap.add_argument("--timeout", type=int, default=1800, help="셀당 제한 시간(초)")
    a = ap.parse_args(argv)
    print("실행 완료:", run(a.disease, a.csv, a.results, a.timeout))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
