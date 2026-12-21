"""질병담당 분석을 실행하거나 서버 환경과 저장된 결과를 점검한다."""

import argparse
import os
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from disease_stages import Analysis, STEPS, output_root, fingerprint
import disease_review as rv
import pandas as pd
import numpy as np


def preflight():
    """검증된 입력, 패키지 버전, 출력 권한을 모형 적합 전에 확인한다."""
    print(rv.nt.check_environment())
    monthly = rv.load()
    monthly.index.name = "Month"
    root = output_root()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        (Path(folder) / "probe").write_text("OK", encoding="utf8")
    print("입력 월 수", len(monthly), "출력 쓰기 확인", root)
    print(pd.Series(fingerprint(monthly)).to_string())


def verify(folder, disease):
    """파일 간 일관성 및 고정 원점 예측 성능을 독립적으로 다시 계산한다."""

    def read(key):
        return pd.read_csv(folder / (key + ".csv"), index_col=0)

    summary = read("10_summary")
    if (
        len(summary) != 1
        or summary.iloc[0]["담당"] != rv.OWNERS[disease]
        or summary.iloc[0]["질환"] != disease
    ):
        raise ValueError("질환·담당 불일치")
    tab = read("07_selection")
    eligible = tab[tab["최종적격"].astype(str) == "True"].sort_values(
        "평균", kind="stable"
    )
    paths = read("08_forecast")
    metrics = read("08_metrics")
    if (folder / "08_test_rolling.csv").is_file():  # 보조 테스트 도입(12/21) 이전 실행은 건너뛴다
        rolling = read("08_test_rolling")
        first = rolling[(rolling.학습 == 104) & (rolling.모형 == rv.BASE)].MASE
        main = metrics[(metrics.모형 == rv.BASE) & (metrics.기간 == "전체")].MASE
        if len(first) != 1 or len(main) != 1 or not np.isclose(first.iloc[0], main.iloc[0]):
            raise ValueError("보조 테스트 104개월 행과 본 테스트 불일치")
    # 결과에 관계없이 예측 달력과 전년동월 기준을 먼저 검산한다.
    if not pd.to_datetime(paths.index).equals(
        pd.date_range("2022-09", periods=24, freq="MS")
    ):
        raise ValueError("예측 월 누락 또는 순서 오류")
    if not {"실제", rv.BASE}.issubset(paths.columns):
        raise ValueError("실제값 또는 전년동월 누락")
    if not np.isfinite(paths.to_numpy(dtype=float)).all():
        raise ValueError("예측 수치 오류")
    baseline = paths[rv.BASE].to_numpy()
    if not np.array_equal(baseline[:12], baseline[12:]):
        raise ValueError("전년동월 2년 반복 오류")
    if eligible.empty:
        if "보류" not in summary.iloc[0]["상태"] or "후보" in summary:
            raise ValueError("후보 보류 판정 누락")
        fields = ["전년동월", "기준첫해", "기준둘째해"]
        if not set(fields).issubset(summary.columns):
            raise ValueError("보류 시 기준 성능 누락")
        check_mase(paths, metrics, summary, [(rv.BASE, fields)])
        return summary
    chosen = summary.iloc[0]["후보"]
    if (
        eligible.index[0] != chosen
        or read("09_diagnostics").at[chosen, "판정"] != "충족"
    ):
        raise ValueError("검증 순위 또는 최종 진단 불일치")
    if not {chosen, "하한", "상한"}.issubset(paths.columns) or not (
        paths[chosen].between(paths.하한, paths.상한).all()
    ):
        raise ValueError("예측 수치·구간 오류")
    check_mase(
        paths,
        metrics,
        summary,
        [
            (chosen, ["테스트", "첫해", "둘째해"]),
            (rv.BASE, ["전년동월", "기준첫해", "기준둘째해"]),
        ],
    )
    return summary


def check_mase(paths, metrics, summary, models):
    """저장된 분모와 월별 예측·실제값으로 전체·연차별 MASE를 다시 계산한다."""
    if (metrics.분모.nunique() != 1 or not np.isfinite(metrics.분모).all()
            or not (metrics.분모 > 0).all()):
        raise ValueError("연차별 분모 불일치")
    for model, fields in models:
        errors = (paths[model] - paths.실제).abs()
        for label, block, field in zip(
            ["전체", "1년차", "2년차"],
            [errors, errors.iloc[:12], errors.iloc[12:]],
            fields,
        ):
            expected = block.mean() / metrics.분모.iloc[0]
            saved = metrics.loc[
                (metrics.모형 == model) & (metrics.기간 == label), "MASE"
            ]
            if len(saved) != 1 or not np.allclose(
                [saved.iloc[0], summary.iloc[0][field]], expected, rtol=1e-8, atol=1e-10
            ):
                raise ValueError(f"{model} {label} MASE 불일치")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="서버 사전 점검")
    mode.add_argument("--verify", type=Path, help="검증할 단일 질환의 실행 폴더")
    parser.add_argument(
        "notebook", nargs="?", choices=[v + ".ipynb" for v in rv.OWNERS.values()]
    )
    args = parser.parse_args()
    if args.check:
        preflight()
        return
    if args.verify:
        summary = pd.read_csv(args.verify / "10_summary.csv")
        print(verify(args.verify, summary.질환.iloc[0]).T)
        return
    targets = (
        [args.notebook.removesuffix("담당.ipynb")] if args.notebook else list(rv.OWNERS)
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    summaries = []
    hashes = set()
    for disease in targets:
        run = Analysis(disease, show=False, folder=output_root() / disease / stamp)
        hashes.add(fingerprint(run.monthly)["sha256"])
        if len(hashes) > 1:
            raise ValueError("질환 간 월별 입력이 다릅니다. 취합을 중단합니다.")
        for step in STEPS:
            print(disease, step, flush=True)
            getattr(run, step)()
        summaries.append(verify(run.out, disease))
    if len(summaries) > 1:
        target = output_root() / ("summary_" + stamp + ".csv")
        pd.concat(summaries, ignore_index=True).to_csv(
            target, index=False, encoding="utf-8-sig"
        )
        print("검증 완료 및 취합", target)


if __name__ == "__main__":
    main()
