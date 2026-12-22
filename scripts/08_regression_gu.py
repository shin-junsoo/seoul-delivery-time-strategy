"""08. 구별 물량 ↔ 소요시간 회귀 (07의 M3 를 25개 구 각각에 적용).

질문: 구 g 로 도착하는 일 택배 물량이 1만 건 많은 날, 구 g 의 업무시간 10km 소요시간은 몇 분 달라지는가?
      (연관성이며 인과 효과가 아님)

종속변수 cost : 구 g 의 업무시간(컬럼 09~18시) 10km 소요(분) = 600 * sum(t) / sum(w)   (daily_gu_work.csv)
설명변수 vol1 : 구 g 의 일 도착 물량(만 건 단위)                                       (vol_gu_daily.csv)
모형 M3        : cost ~ vol1 + C(dow) + C(month) + hol + pre_hol + post_hol  (07 과 동일한 달력 통제)
표준오차       : HAC(Newey-West) maxlags=7 (07 과 동일). 보조로 maxlags=14.

다중검정: 25개 구를 동시에 검정한다. 모든 귀무가설이 참이고 검정이 적절하다면 보정 전 기대 거짓 양성 수는
          0.05 * 25 = 약 1.25개이다(반드시 그만큼 나온다는 뜻도, 유의한 구가 거짓 양성이라는 뜻도 아니다).
          원 p값과 함께 Holm(가족오류율)·Benjamini-Hochberg(FDR) 보정 p값을 기록한다.
          '유의한 구가 있다'는 주장은 보정 p값 기준으로만 한다.
          주의: 저장되는 95% 신뢰구간(CI하한/CI상한)은 구별 개별 구간이며 다중검정 보정 구간이 아니다.
                따라서 구간이 0을 제외해도(원 p<0.05) 보정 p값은 유의하지 않을 수 있다.

누락 처리: 2023-01-22(설 연휴 일요일)에 8개 구(강북·노원·동작·서대문·용산·은평·종로·중구)의 물량 행이 원본 csv 에 없다.
          나머지 17개 구는 그날 행이 있고 물량이 0이다.
          서울 열린데이터광장 안내(SeoulConsumerLogistics.do)에는 'K-익명성 지침에 따라 값이 3 이하이면 NULL 처리'라고 적혀 있다.
          그러나 내려받은 csv 에는 NaN 이 없고 1~3 값도 남아 있어, 이 규칙이 파일에 어떻게 반영됐는지(NULL 이 0 으로
          바뀌었는지, 행이 생략됐는지)는 확인하지 못했다. 따라서 그날 물량은 '정확히 0'이 아니라 '매우 작아 가려진 값'일
          수 있다고 보고, 25개 구 모두에서 그날을 제외하는 S3 를 기본값으로 쓴다. S1·S2 는 민감도로 함께 기록한다.
  S1 누락=0 채움   : 8건의 물량을 0 으로 간주 (모든 구 n=365)
  S2 누락 제외     : 8건만 제외 (해당 8개 구 n=364, 나머지 n=365. 구마다 그날의 처리가 달라 비교가 어렵다)
  S3 1/22 전체 제외: 25개 구 모두에서 2023-01-22 를 제외 (모든 구 n=364, 기본값)
  제외된 조합은 regression_gu_dropped.csv 에 기록한다.

출력: data/processed/regression_gu_results.csv (S3, 기본), regression_gu_sensitivity.csv (S1~S3 전체),
      regression_gu_summary.json, regression_gu_dropped.csv
"""
import json

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from common import PROC, build_calendar
from regress_lib import fit

FORMULA = "cost ~ vol1 + C(dow) + C(month) + hol + pre_hol + post_hol"
JAN22 = 20230122


def run_all(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g, d in df.groupby("gu"):
        d = d.sort_values("일자")   # HAC 는 관측 순서에 의존하므로 날짜순 정렬을 명시한다
        r, r14 = fit(d, FORMULA, term="vol1"), fit(d, FORMULA, term="vol1", maxlags=14)
        rows.append(dict(gu=g, n=r["n"], 평균물량_일=d["vol"].mean(), 평균cost=d["cost"].mean(),
                         계수_분per만건=r["coef"], HAC표준오차=r["se"], CI하한=r["lo"], CI상한=r["hi"], p값=r["p"],
                         CI하한_lag14=r14["lo"], CI상한_lag14=r14["hi"], 고전SE=r["se_ols"],
                         R2=r["r2"], 보정R2=r["adj_r2"]))
    res = pd.DataFrame(rows)
    res["p_holm"] = multipletests(res["p값"], method="holm")[1]
    res["p_BH"] = multipletests(res["p값"], method="fdr_bh")[1]
    res["유의_원p"] = res["p값"] < 0.05
    res["유의_BH"] = res["p_BH"] < 0.05
    return res.sort_values("p값").reset_index(drop=True)


def load_inputs():
    """속도(구별 일 cost)와 물량(구별 일 도착 물량) 자료를 읽는다. 2023년만 사용."""
    sp = pd.read_csv(PROC / "daily_gu_work.csv", encoding="utf-8-sig")
    sp = sp[sp["일자"] // 10000 == 2023].copy()
    sp["cost"] = 600 * sp["t"] / sp["w"]
    vo = pd.read_csv(PROC / "vol_gu_daily.csv", encoding="utf-8-sig")
    vo = vo[vo["일자"] // 10000 == 2023]
    return sp, vo


def join_sources(sp: pd.DataFrame, vo: pd.DataFrame):
    """(일자, 구) 기준 outer 결합. 반환: (full, drop). full 의 _merge 열은 both/left_only(물량 없음)/right_only(속도 없음)."""
    full = sp[["일자", "gu", "cost"]].merge(vo, on=["일자", "gu"], how="outer", validate="1:1", indicator=True)
    drop = full[full["_merge"] != "both"].copy()
    drop["누락"] = drop["_merge"].map({"left_only": "물량 자료에 없음", "right_only": "속도 자료에 없음"})
    drop = drop[["일자", "gu", "누락"]].sort_values(["gu", "일자"])
    return full, drop


def prep(x: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """달력 변수·요일·월·vol1(만 건)을 붙이고 cost/vol1 이 비어 있는 행을 버린다."""
    x = x.drop(columns="_merge", errors="ignore").merge(cal, on="일자", validate="m:1")
    dt = pd.to_datetime(x["일자"].astype(str))
    x["dow"], x["month"] = dt.dt.dayofweek, dt.dt.month
    x["vol1"] = x["vol"] / 1e4
    return x.dropna(subset=["cost", "vol1"])


def build_scenarios(full: pd.DataFrame, cal: pd.DataFrame) -> dict:
    """1월 22일 처리 방식별 회귀 입력. S1 누락=0 채움, S2 누락 제외, S3 1/22 전체 제외(기본)."""
    both = full[full["_merge"] == "both"]
    filled = full[full["_merge"] != "right_only"].copy()           # 속도 자료가 있는 모든 (일자, 구)
    filled["vol"] = filled["vol"].fillna(0.0)                      # 물량 행이 없으면 0 으로 간주
    return {
        "S1 누락=0 채움": prep(filled, cal),
        "S2 누락 제외": prep(both, cal),
        "S3 1/22 전체 제외(기본)": prep(both[both["일자"] != JAN22], cal),
    }


def summarize(name: str, d: pd.DataFrame, res: pd.DataFrame) -> dict:
    return dict(
        n_obs=int(len(d)), n_sig_raw_p05=int(res["유의_원p"].sum()), n_sig_holm_p05=int((res["p_holm"] < 0.05).sum()),
        n_sig_BH_p05=int(res["유의_BH"].sum()), n_positive_coef=int((res["계수_분per만건"] > 0).sum()),
        min_p=float(res["p값"].min()), min_p_holm=float(res["p_holm"].min()), min_p_BH=float(res["p_BH"].min()))


if __name__ == "__main__":
    sp, vo = load_inputs()
    full, drop = join_sources(sp, vo)
    drop.to_csv(PROC / "regression_gu_dropped.csv", index=False, encoding="utf-8-sig")
    print("결합에서 누락된 (일자, 구):")
    print(drop.to_string(index=False))

    cal = pd.DataFrame(build_calendar())
    scenarios = build_scenarios(full, cal)

    allres, summ = [], dict(join=dict(speed_rows=len(sp), vol_rows=len(vo), dropped=len(drop)), scenarios={})
    for name, d in scenarios.items():
        res = run_all(d)
        res.insert(0, "시나리오", name)
        allres.append(res)
        summ["scenarios"][name] = summarize(name, d, res)
        if name.startswith("S3"):
            res.drop(columns="시나리오").to_csv(PROC / "regression_gu_results.csv", index=False, encoding="utf-8-sig")
    summ["n_gu"] = 25
    summ["n_expected_false_positive_p05_if_all_null"] = 1.25

    sens = pd.concat(allres, ignore_index=True)
    sens.to_csv(PROC / "regression_gu_sensitivity.csv", index=False, encoding="utf-8-sig")
    json.dump(summ, open(PROC / "regression_gu_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    piv = sens.pivot(index="gu", columns="시나리오", values=["계수_분per만건", "p값"])
    piv.columns = [f"{a}|{b[:2]}" for a, b in piv.columns]
    piv["n(S1/S2/S3)"] = sens.pivot(index="gu", columns="시나리오", values="n").astype(str).agg("/".join, axis=1)
    print(piv.sort_values("p값|S3").round(4).to_string())
    print(json.dumps(summ, ensure_ascii=False, indent=1))
