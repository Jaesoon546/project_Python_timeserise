"""눈병과 피부염의 제한된 후보군. 테스트 자료를 전달하지 않는다."""
import numpy as np
import pandas as pd

import nhis_ts as nt
import nhis_disease as nd


def orders(disease):
    # 공통 저차 모형을 보존하고 눈병에만 추가한다.
    yield from [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (1, 1), (1, 2), (2, 1)]
    if disease == "눈병":
        yield from [(3, 0), (4, 0), (3, 1), (2, 2), (1, 3), (0, 4)]
        # 분기·반기·세 분기와 학습 차분 ACF의 8시차. 목록에 적힌 계수만 적합한다.
        for lag in (3, 6, 8, 9):
            for q in (0, 1):
                yield [1, lag], q
                if lag != 3:  # [1,2,3]은 p=3과 동일
                    yield [1, 2, lag], q
            for p in (0, 1, 2):
                yield p, [1, lag]


def candidates(disease):
    if disease == "눈병":
        families = [(0, (0, 1, 1, 12))]
    elif disease == "피부염":
        families = [(0, (1, 0, 0, 12))] + [(k, (0, 0, 0, 12)) for k in (1, 2, 3)]
    else:
        raise ValueError("눈병·피부염 전용")
    for k, seasonal in families:
        for p, q in orders(disease):
            name = f"SARIMAX({p},1,{q})({', '.join(map(str, seasonal[:3]))})12"
            if k:
                name = f"ARIMAX({p},1,{q}) + Fourier K={k}"
            yield nt.Candidate(name, (p, 1, q), seasonal, use_exog=True), k


def screen(disease, y, monthly):
    """세 원점의 예측과 80·104개월 진단을 기록한다. 통과자가 없어도 표를 반환한다."""
    dates = pd.date_range("2014-01", periods=104, freq="MS")
    if not y.index.equals(dates) or not monthly.index.equals(dates):
        raise ValueError("2014-01~2022-08만 허용합니다.")
    if not y.astype(float).equals(monthly[nt.disease_info(disease)["col"]].astype(float)):
        raise ValueError("질환과 예측 대상이 다릅니다.")
    rows = []
    for candidate, k in candidates(disease):
        row = {"모형": candidate.name, "K": k, "적격": False,
               "검증 MASE": np.nan, "롤링 평균": np.nan, "제외 사유": ""}
        rows.append(row)
        try:
            cv, diag, _ = nd.validation(y, monthly, candidate, k)
            scores = cv["MASE"].to_numpy()
            if len(scores) != 3 or not np.isfinite(scores).all():
                raise ValueError("세 원점 MASE 필요")
            row.update({str(o): v for o, v in zip(cv["원점"], scores)})
            row.update({"검증 MASE": scores[-1], "롤링 평균": scores.mean(),
                        "원점 경고": " | ".join(filter(None, cv["적합 경고"]))})
            row.update({f"80 {key}": val for key, val in diag.items()})
            if not diag["종합 통과"]:
                row["제외 사유"] = "80개월 진단"
                continue
            x = nd.design(monthly, candidate, dates[-1], k)
            res, row["재적합 경고"] = nd.fit(y, x, candidate)
            final = nd.diagnostics(res, y, x, candidate)
            row.update({f"104 {key}": val for key, val in final.items()})
            row["적격"] = final["종합 통과"]
            if not row["적격"]:
                row["제외 사유"] = "104개월 진단"
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            row["제외 사유"] = str(exc)
    return pd.DataFrame(rows).set_index("모형").sort_values(
        ["적격", "검증 MASE", "롤링 평균"], ascending=[False, True, True])


def choose(disease, table):
    eligible = table.loc[table["적격"]].sort_values(["검증 MASE", "롤링 평균"])
    if eligible.empty:
        raise RuntimeError("종합 통과 후보 없음. 09_selection.csv 확인 후 테스트 보류")
    return next(pair for pair in candidates(disease) if pair[0].name == eligible.index[0])
