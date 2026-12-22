"""날짜별 24시간 교통 예측을 배송 시뮬레이션에 연결한다.

예측은 scripts/10_train_prediction.py 가 학습 때 함께 저장한 계수 파일
(prediction_interaction_coefficients_2023_24h.csv)로 계산한다. 선형 회귀의 예측은
설계행렬 × 계수이므로 저장된 모델(pickle, 구당 약 40MB)을 불러온 결과와 같다
(tests/test_prediction_connection.py 에서 대조). pickle 은 용량 때문에 저장소에 없다.
"""
import datetime as dt
import itertools
from functools import lru_cache
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrix

from scripts.common import build_calendar, HOLIDAYS_ALL
from sim_core import World

PROC = Path(__file__).parent / "data" / "processed"


def calendar_features(date):
    date = dt.date.fromisoformat(str(date))
    if not 2022 <= date.year <= 2030:
        raise ValueError("예측 날짜는 2022~2030년을 지원합니다.")
    years = [date.year - 1, date.year, date.year + 1]
    dates = set(holidays.KR(years=years).keys())
    # 기존 학습·테스트 달력과 동일한 정의를 유지한다.
    known_2022 = {20220101, 20220131, 20220201, 20220202, 20220301, 20220309,
                  20220505, 20220508, 20220601, 20220606, 20220815, 20220909,
                  20220910, 20220911, 20220912, 20221003, 20221009, 20221010, 20221225}
    dates = {d for d in dates if d.year not in (2022, 2023)}
    dates |= {dt.datetime.strptime(str(i), "%Y%m%d").date()
              for i in (known_2022 | HOLIDAYS_ALL) if i // 10000 in (2022, 2023)}
    codes = {int(d.strftime("%Y%m%d")) for d in dates}
    code = int(date.strftime("%Y%m%d"))
    flags = build_calendar(code, code, holidays=codes)[0]
    return dict(dow=date.weekday(), month=date.month, **{k: flags[k] for k in ("hol", "pre_hol", "post_hol")})


COEF_FILE = PROC / "prediction_interaction_coefficients_2023_24h.csv"
MODEL = "calendar_interaction"
# 학습 공식(scripts/10_train_prediction.py, manifest.json)의 우변과 같아야 한다.
RHS = "C(h) * C(dow) + C(month) + hol + pre_hol + post_hol"


def load_coefficients():
    """(설계행렬 정보, 계수표[항 x 구]). 계수 파일이 바뀌면 다시 읽는다."""
    stat = COEF_FILE.stat()
    return _load_coefficients(stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=2)
def _load_coefficients(_mtime, _size):
    """모든 범주 수준을 담은 기준표로 학습 때와 같은 열 구성을 만든다."""
    ref = pd.DataFrame(list(itertools.product(range(1, 25), range(7), range(1, 13))),
                       columns=["h", "dow", "month"]).assign(hol=0, pre_hol=0, post_hol=0)
    info = dmatrix(RHS, ref).design_info
    coef = pd.read_csv(COEF_FILE, encoding="utf-8-sig")
    table = coef[coef["model"].eq(MODEL)].pivot(index="term", columns="gu", values="coefficient")
    if set(table.index) != set(info.column_names) or table.isna().any().any():
        raise ValueError("계수 파일의 항이 예측 공식과 맞지 않습니다. scripts/10_train_prediction.py --mode interaction --full-day 로 다시 만드세요.")
    return info, table.loc[info.column_names]


def predict_cost(date):
    flags = calendar_features(date)
    names = pd.read_csv(PROC / "gu_geo.csv", encoding="utf-8-sig")["구"].tolist()
    x = pd.DataFrame({"h": range(1, 25), **flags})
    info, table = load_coefficients()
    design = np.asarray(build_design_matrices([info], x)[0])
    wide = pd.DataFrame((design @ table[names].to_numpy()).T,
                        index=pd.Index(names, name="gu"), columns=range(1, 25))
    if wide.shape != (25, 24) or not np.isfinite(wide.to_numpy()).all() or (wide <= 0).any().any():
        raise ValueError("예측 교통값에 결측 또는 0 이하 값이 있습니다.")
    return wide


def predicted_world(date):
    wide = predict_cost(date)
    rk = pd.read_csv(PROC / "road_km.csv", index_col=0, encoding="utf-8-sig")
    geo = pd.read_csv(PROC / "gu_geo.csv", encoding="utf-8-sig")
    share = pd.read_csv(PROC / "vol_share.csv", encoding="utf-8-sig").set_index("gu")["비중%"]
    return World(wide, rk, geo, share, same_day=True)


def compare_dates(date_a, date_b, names, n_total, service_minutes, start, world_loader=predicted_world):
    """동일한 배송 조건에서 각 날짜의 최적 방문 순서를 비교한다."""
    rows, curves = [], []
    for date in [date_a, date_b]:
        label = str(date)
        w = world_loader(label)
        flags = calendar_features(label)
        row = {"날짜": label, "요일": "월화수목금토일"[flags["dow"]],
               "공휴일": bool(flags["hol"]), "연휴 직전": bool(flags["pre_hol"]),
               "연휴 직후": bool(flags["post_hol"]), "시작 시각": start,
               "주행(분)": np.nan, "정차(분)": n_total * service_minutes,
               "총 소요(분)": np.nan, "종료 시각": np.nan, "최적 순서": "", "상태": "당일 완료 가능"}
        try:
            e = w.evaluate(names, n_total, service_minutes, start)
            best = e["io"]
            row.update({"주행(분)": float(e["drive"][best]),
                        "총 소요(분)": float((e["finish"][best] - start) * 60),
                        "종료 시각": float(e["finish"][best]),
                        "최적 순서": " → ".join(w.names[i] for i in e["perms"][best])})
        except ValueError as exc:
            row["상태"] = str(exc)
        rows.append(row)
        curve = w.start_curve(names, n_total, service_minutes, range(5, 15))
        curve["날짜"] = label
        curves.append(curve)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)
