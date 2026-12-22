"""2022/2023년 날짜·구·업무시간대별 예측 후보 자료 생성.

실행: py scripts/09_build_prediction_data.py
      py scripts/09_build_prediction_data.py --year 2022
cost는 분/10km, vol은 구별 하루 도착 건수(시간대별 물량이 아님).
물량 누락을 0으로 채우지 않는다. 1/22는 08번과 동일하게 학습 제외 표시.
"""
import json
import argparse

import numpy as np
import pandas as pd

from common import RAW, PROC, WORK_HOURS, build_calendar, norm_hour_columns


HOLIDAYS_2022 = {
    20220101, 20220131, 20220201, 20220202, 20220301, 20220309,
    20220505, 20220508, 20220601, 20220606, 20220815,
    20220909, 20220910, 20220911, 20220912, 20221003,
    20221009, 20221010, 20221225, 20230101,
}


def build(year=2023, full_day=False):
    hours = list(range(1, 25)) if full_day else WORK_HOURS
    suffix = "_24h" if full_day else ""
    if year not in (2022, 2023):
        raise ValueError("지원 연도: 2022, 2023")
    files = sorted((RAW / "speed_parquet").glob(f"speed_{year}??.parquet"))
    if len(files) != 12:
        raise ValueError(f"{year}년 12개월 교통 자료가 필요합니다.")
    parts = []
    invalid_speed_count = 0
    for path in files:
        raw = norm_hour_columns(pd.read_parquet(path))
        raw = raw[raw["기능유형구분"] != "도시고속도로"].copy()
        distance = raw["거리"].to_numpy(float)
        for hour in hours:
            speed = raw[f"{hour:02d}시"].to_numpy(float)
            valid = np.isfinite(speed) & (speed > 0) & np.isfinite(distance) & (distance > 0)
            invalid_speed_count += int((~valid).sum())
            x = raw[["일자", "권역구분"]].copy()
            x["t"] = np.divide(distance, speed, out=np.zeros_like(speed), where=valid)
            x["w"] = np.where(valid, distance, 0.0)
            x = x.groupby(["일자", "권역구분"])[["t", "w"]].sum().reset_index()
            x = x.rename(columns={"권역구분": "gu"})
            x["h"] = hour
            x["cost"] = 600 * x["t"] / x["w"].replace(0, np.nan)
            parts.append(x)
        print(path.name, "done", flush=True)

    df = pd.concat(parts, ignore_index=True)
    if year == 2023:
        vol = pd.read_csv(PROC / "vol_gu_daily.csv", encoding="utf-8-sig")
    else:
        volume_files = sorted((RAW / "logistics").glob(f"OD_SIDO_SEOULGU_{year}??.csv"))
        if len(volume_files) != 12:
            raise ValueError("2022년 12개월 물량 자료가 필요합니다.")
        volumes = []
        for path in volume_files:
            raw_vol = pd.read_csv(path, encoding="cp949")
            cols = [c for c in raw_vol.columns if c.startswith("대분류")]
            if not cols:
                raise ValueError(f"물량 컬럼 없음: {path}")
            raw_vol["vol"] = raw_vol[cols].sum(axis=1, min_count=1)
            volumes.append(raw_vol[["배송년월일", "수하인_구명", "vol"]])
        vol = pd.concat(volumes).groupby(["배송년월일", "수하인_구명"])["vol"].sum(min_count=1).reset_index()
        vol.columns = ["일자", "gu", "vol"]
        vol.to_csv(PROC / f"vol_gu_daily_{year}.csv", index=False, encoding="utf-8-sig")
    vol = vol[vol["일자"] // 10000 == year]
    df = df.merge(vol, on=["일자", "gu"], how="left", validate="m:1")
    calendar = build_calendar(year * 10000 + 101, year * 10000 + 1231,
                              holidays=HOLIDAYS_2022) if year == 2022 else build_calendar()
    df = df.merge(pd.DataFrame(calendar), on="일자", how="left", validate="m:1")
    dates = pd.to_datetime(df["일자"].astype(str))
    df["dow"] = dates.dt.dayofweek
    df["month"] = dates.dt.month
    df["vol1"] = df["vol"] / 1e4
    df["volume_missing"] = df["vol"].isna()
    # 2022년 추석 당일도 18개 구 0 기록·2개 구 누락이 있어 날짜 전체를 표시한다.
    suspect_date = 20220910 if year == 2022 else 20230122
    df["volume_suspect"] = df["일자"].eq(suspect_date) | df["vol"].eq(0)
    df["train_eligible"] = (~df["volume_missing"] & ~df["volume_suspect"]
                            & np.isfinite(df["cost"]) & (df["cost"] > 0))
    df = df[["일자", "gu", "h", "cost", "vol", "vol1", "dow", "month",
             "hol", "pre_hol", "post_hol", "t", "w", "volume_missing",
             "volume_suspect", "train_eligible"]].sort_values(["일자", "gu", "h"]).reset_index(drop=True)

    assert not df.duplicated(["일자", "gu", "h"]).any()
    assert df["일자"].nunique() == 365 and df["gu"].nunique() == 25
    assert len(df) == 365 * 25 * len(hours)
    assert df.groupby(["일자", "gu"]).size().eq(len(hours)).all()
    assert df[["dow", "month", "hol", "pre_hol", "post_hol"]].notna().all().all()

    # 기존 하루 평균과 시간대별 가중 집계가 일치하는지 확인한다.
    daily = df[df.h.isin(WORK_HOURS)].groupby(["일자", "gu"])[["t", "w"]].sum()
    max_difference = None
    if year == 2023:
        old = pd.read_csv(PROC / "daily_gu_work.csv", encoding="utf-8-sig")
        old = old[old["일자"] // 10000 == 2023].set_index(["일자", "gu"])
        old = old.reindex(daily.index)
        max_difference = float((600 * daily.t / daily.w - 600 * old.t / old.w).abs().max())
        if invalid_speed_count == 0:
            assert max_difference < 1e-8
    output = PROC / f"prediction_gu_hour_{year}{suffix}.csv"
    df.to_csv(output, index=False, encoding="utf-8-sig")
    meta = dict(rows=len(df), dates=365, districts=25, hours=hours,
                train_eligible_rows=int(df.train_eligible.sum()),
                missing_volume_rows=int(df.volume_missing.sum()),
                suspect_volume_rows=int(df.volume_suspect.sum()),
                invalid_cost_rows=int((~np.isfinite(df.cost) | (df.cost <= 0)).sum()),
                invalid_link_hour_values=invalid_speed_count,
                daily_cost_max_abs_difference=max_difference,
                cost_unit="분/10km")
    meta.update(cost_unit="분/10km", volume_unit="건/구/일", notes=[
        "vol은 일 물량이며 같은 날짜·구의 모든 시간대에 동일하게 부여한다.",
        "물량 누락은 NaN으로 유지하며 0으로 채우지 않는다.",
        f"물량 0 기록과 {suspect_date}는 불확실성으로 train_eligible=False 처리한다. 테스트에서도 이 표시로 유효 행을 선택한다.",
        "h는 원자료 시간 컬럼 라벨이며 실제 시간 구간 대응은 미확인이다.",
        "도시고속도로 제외. 유한한 양의 속도·거리만 cost 집계에 사용한다."])
    meta["year"] = year
    meta["calendar_source"] = "https://www.kasi.re.kr/kor/publication/post/newsMaterial/28806" if year == 2022 else "common.HOLIDAYS_ALL"
    (PROC / f"prediction_gu_hour_{year}{suffix}_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2023, choices=[2022, 2023])
    parser.add_argument("--full-day", action="store_true", help="01~24시 별도 출력")
    args = parser.parse_args()
    build(args.year, full_day=args.full_day)
