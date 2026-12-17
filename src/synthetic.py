"""실제 데이터 없이 템플릿·테스트를 돌리기 위한 합성 데이터 (공용 테이블과 같은 24열 구조).

값은 주간·연간 계절성과 공휴일 감소만 흉내 낸 가짜 수치다. 분석 결과로 쓰지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import nhis_ts as nt

_FIXED_HOLIDAYS = {  # 월-일: 명칭 (음력 명절·대체공휴일은 생략한 단순화)
    "01-01": "신정", "03-01": "삼일절", "05-05": "어린이날", "06-06": "현충일",
    "08-15": "광복절", "10-03": "개천절", "10-09": "한글날", "12-25": "기독탄신일",
}
_SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
# 질환별 (기본 수준, 연간 정점 day_of_year, 공휴일 비율)
_PARAMS = {"감기진료건수": (400_000, 15, 0.28), "눈병진료건수": (35_000, 200, 0.10),
           "천식진료건수": (20_000, 30, 0.22), "피부염진료건수": (45_000, 210, 0.09)}


def make_synthetic(seed: int = 0) -> pd.DataFrame:
    """공용 테이블 p3_db.nhis_national_ready 와 같은 열 이름·순서의 3,896행 × 24열 가짜 데이터."""
    rng = np.random.default_rng(seed)
    d = pd.Series(pd.date_range(nt.START, nt.END, freq="D"))
    df = pd.DataFrame({nt.DATE_COL: d})
    md = d.dt.strftime("%m-%d")
    names = md.map(_FIXED_HOLIDAYS)
    is_hol = names.notna().astype(int).values
    dow = d.dt.dayofweek.values
    doy = d.dt.dayofyear.values
    week = np.array([1.25, 1.0, 0.95, 0.95, 1.0, 0.6, 0.15])[dow]
    for col, (level, peak, hol_ratio) in _PARAMS.items():
        annual = 1 + 0.4 * np.cos(2 * np.pi * (doy - peak) / 365.25)
        mult = np.where(is_hol == 1, hol_ratio, week)
        noise = rng.lognormal(0, 0.05, len(d))
        df[col] = np.round(level * annual * mult * noise).astype(int)
    iso = d.dt.isocalendar()
    df["year"], df["quarter"], df["month"], df["day"] = d.dt.year, d.dt.quarter, d.dt.month, d.dt.day
    df["day_of_week"], df["day_of_year"] = dow, doy
    df["iso_year"], df["week_of_year"] = iso.year.astype(int).values, iso.week.astype(int).values
    df["season"] = d.dt.month.map(_SEASON)
    df["is_weekend"] = (dow >= 5).astype(int)
    df["holiday_name"] = names.fillna("없음")
    df["holiday_type"] = np.where(is_hol == 1, "일반공휴일", "없음")
    df["is_holiday"] = is_hol
    nxt, prv = np.roll(is_hol, -1), np.roll(is_hol, 1)
    nxt[-1], prv[0] = 0, 0
    df["is_before_holiday"] = ((nxt == 1) & (is_hol == 0)).astype(int)
    df["is_after_holiday"] = ((prv == 1) & (is_hol == 0)).astype(int)
    for info in nt.DISEASES.values():
        df[info["phase"]] = 1 + (d >= "2020-03-01").astype(int) + (d >= "2022-06-01").astype(int)
    assert df.shape == nt.EXPECTED_SHAPE, df.shape
    return df
