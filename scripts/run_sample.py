"""샘플 자료로 다변량 분석 흐름을 처음부터 끝까지 실행하고 결과를 스스로 검산한다.

    python scripts/run_sample.py                   # 저장소에 포함된 합성 월별 샘플(tests/sample_monthly.csv)
    python scripts/run_sample.py --csv 실제.csv    # 권한이 있는 전국 일별 CSV (결과는 공개 저장소에 올리지 않음)

순서: 1 샘플 읽기·재생성 대조 → 2 80·24·24 분할 확인 → 3 12번 비교(ARX·VARX·HWES 등, 4원점)
→ 4 저장 경로로 MASE 재계산 → 5 13·14번 2변량 고정 사양 3원점 예측 → 6 경계 입력 거부 확인 → 7 저장·manifest.
상태공간 VARMAX는 시간이 오래 걸려 생략한다(12번 노트북 RUN_STATE). 마지막 줄이 PASS로 시작하면 성공이다.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nhis_ts as nt  # noqa: E402
import mv_comparison as mc  # noqa: E402
import mv_pairs as mp  # noqa: E402
from audit_evidence import check_paths  # noqa: E402
from rolling_audit import mase  # noqa: E402
from synthetic import make_synthetic  # noqa: E402

SAMPLE = ROOT / "tests" / "sample_monthly.csv"
REPORT_MODELS = ("전년동월", "HWES", "질환별 고정", "ARX", "VARX")


def sample_monthly(seed=0):
    """합성 일별 자료(실제 테이블과 같은 24열)를 월별로 집계한다. 실제 진료건수와 무관하다."""
    return nt.to_monthly(nt.prepare(make_synthetic(seed)))


def read_monthly(path):
    m = pd.read_csv(path, index_col=0, parse_dates=True, encoding="utf-8-sig")
    m.index = pd.DatetimeIndex(m.index, freq="MS")
    return m


def load(csv):
    if csv:
        return nt.to_monthly(nt.prepare(nt.load_csv(csv))), "csv"
    fresh = sample_monthly()
    if SAMPLE.exists():
        saved = read_monthly(SAMPLE)
        cols = list(saved.columns)
        if not (saved.index.equals(fresh.index) and np.allclose(saved[cols], fresh[cols], rtol=0, atol=1e-6)):
            raise ValueError("tests/sample_monthly.csv가 합성 자료 생성 결과와 다릅니다")
        return saved, "sample"
    return fresh, "generated"


def pair_forecasts(monthly):
    """보고서 8장의 두 고정 사양(희소·베이지안)을 56·68·80개월 원점에서 예측해 단독 ARX와 비교한다."""
    rows = []
    for j, (cfg, p, family, param) in mp.FOCUS.items():
        spec = SimpleNamespace(kind=cfg[0], k=cfg[1], event=cfg[2], j=j, family=family, param=param)
        lags = tuple(range(1, p + 1)) + (12,)
        _, cv = mp.fixed(monthly, j)
        for n in (56, 68, 80):
            cols = [mc.COLS[0], mc.COLS[j]]
            try:
                pred = mp.pred_reduced(monthly.iloc[:n + 24], n, spec, lags)
                y = monthly[pred.columns]
                score, error = mase(y.iloc[:n], y.iloc[n:n + 24], pred), ""
            except ValueError as exc:  # 안정성·예측 실패는 기록만 하고 다른 후보로 바꾸지 않는다
                score, error = pd.Series(np.nan, index=cols), str(exc)
            for col in cols:
                name = col.replace("진료건수", "")
                ref = cv[(cv.target == name) & (cv.n == n)]
                rows.append(dict(조합=f"감기·{mp.ms.NAMES[j]}", 모형=family, 원점=n, 질환=name,
                                 MASE=float(score.get(col, np.nan)), ARX=float(ref.ARX.iloc[0]) if len(ref) else np.nan,
                                 오류=error))
    return pd.DataFrame(rows)


def edge_cases(monthly):
    """잘못된 입력이 조용히 점수를 만들지 않고 거부되는지 확인한다."""
    y = monthly[mc.COLS].astype(float)
    tr, ac = y.iloc[:80], y.iloc[80:104]
    bad_month = monthly.drop(monthly.index[5])
    neg = monthly.copy()
    neg.iloc[3, neg.columns.get_loc(mc.COLS[0])] = -1
    inf = ac.copy()
    inf.iloc[0, 0] = np.inf
    cases = {
        "학습·예측 기간 겹침": lambda: mase(y.iloc[:81], ac, ac),
        "예측 월 불일치": lambda: mase(tr, ac, ac.shift(1, freq="MS")),
        "비유한 예측": lambda: mase(tr, ac, inf),
        "월 누락 자료": lambda: mc.run(bad_month, run_state=False, progress=lambda s: None),
        "음수 진료건수": lambda: mc.run(neg, run_state=False, progress=lambda s: None),
    }
    out = []
    for name, fn in cases.items():
        try:
            fn()
        except ValueError as exc:
            out.append(dict(사례=name, 결과="거부", 메시지=str(exc)[:80]))
        else:
            raise AssertionError(f"거부되지 않음: {name}")
    return pd.DataFrame(out)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", help="전국 일별 CSV (없으면 합성 샘플)")
    ap.add_argument("--out", default=str(ROOT / "results" / "sample"))
    ap.add_argument("--write-sample", action="store_true", help="tests/sample_monthly.csv 다시 생성")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.write_sample:
        sample_monthly().to_csv(SAMPLE, encoding="utf-8-sig")
        print(f"저장: {SAMPLE}")
    monthly, source = load(a.csv)
    print(f"1 자료: {source}, {len(monthly)}개월 × {len(monthly.columns)}열")
    if not monthly.index.equals(pd.date_range("2014-01", periods=128, freq="MS")):
        raise ValueError("2014-01부터 연속된 월별 128개월이 필요합니다")
    print("2 분할: 학습 80 / 검증 24 / 테스트 24개월, 롤링 원점 56·68·80")
    edges = edge_cases(monthly)
    tables = mc.run(monthly, run_state=False, progress=lambda s: print("3 비교 원점", s))
    checked, skipped = 0, []
    whole = tables["scores"][tables["scores"]["기간"] == "전체"]
    for col in mc.COLS:
        name = col.replace("진료건수", "")
        for model in REPORT_MODELS:
            n = len(whole[(whole["질환"] == name) & (whole["모형"] == model)])
            if n < 4:  # 수렴 실패 등으로 제외된 원점은 diagnostics에 사유가 남는다
                skipped.append(f"{name} {model} {4 - n}원점")
                continue
            check_paths(tables["paths"], tables["scores"], monthly[col], model, name)
            checked += 4
    print(f"4 MASE 재계산 일치: {checked}건, 제외 기록: {', '.join(skipped) or '없음'}")
    pairs = pair_forecasts(monthly)
    print(f"5 2변량 고정 사양 예측: {pairs.MASE.notna().sum()}건 성공, {pairs.오류.ne('').sum()}건 실패 기록")
    print(f"6 경계 입력 거부: {len(edges)}/{len(edges)}건")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"summary.csv": tables["summary"], "scores.csv": tables["scores"], "paths.csv": tables["paths"],
             "pairs.csv": pairs, "edge_cases.csv": edges}
    for name, frame in files.items():
        frame.to_csv(out / name, index=False, encoding="utf-8-sig")
    manifest = dict(source=source, seconds=round(time.time() - t0, 1), python=platform.python_version(),
                    pandas=pd.__version__, numpy=np.__version__,
                    inputs={"sample_monthly.csv": sha(SAMPLE)} if source == "sample" else {},
                    code={p.name: sha(p) for p in sorted((ROOT / "src").glob("*.py"))},
                    outputs={name: sha(out / name) for name in files})
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    msg = (f"PASS | {checked} MASE 재계산, 2변량 {len(pairs)}건, 경계 입력 {len(edges)}건 거부, "
           f"{manifest['seconds']}초 → {out}")
    print(msg)
    return msg


if __name__ == "__main__":
    main()
