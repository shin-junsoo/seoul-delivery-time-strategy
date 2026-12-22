"""07. 물량 ↔ 소요시간 회귀 분석 (달력 요인을 통제).

질문: 같은 요일·월·휴일 조건에서 서울 일 택배 물량이 10만 건 많을 때, 업무시간 10km 소요시간은 몇 분 달라지는가?
      (연관성이며 인과 효과가 아님: 날씨·전체 교통량 등은 통제하지 않음)

종속변수 cost : 업무시간(컬럼 09~18시) 10km 소요(분), 서울 전체, 도시고속도로 제외 (04 결과 daily_city.csv)
설명변수 vol10: 일 도착 물량(만 건 아님, 10만 건 단위)
달력 변수는 common.build_calendar() 로 '달력만으로' 정의(물량·속도 값을 보지 않고 정의하는 것이 원칙.
단, 분석자가 물량 하위 10% 제외 방식을 먼저 시험해 저물량일 목록을 본 뒤에 만들었으므로 완전한 사전 지정은 아님).

모형
  M1  cost ~ vol10                                       단순 관계
  M2  M1 + 요일 + 월                                      주간·계절 패턴
  M3  M2 + 공휴일 + 연휴 직전 + 연휴 직후                   (주 모형) 휴일 특성까지
민감도
  S1  M3, 평일(월~금)만
  S2  M2, 평일 중 공휴일·직전·직후를 제외한 '평범한 평일'만
  S3  M2, 평일 중 물량 하위 10% 제외 (이전 방식과 비교용)
  S4  M3, 2023-01-22 제외. 그날 서울 전체 물량이 0 으로 기록돼 vol10 의 최저점이다. 서울 열린데이터광장 안내에는
      '값이 3 이하이면 NULL 처리(K-익명성)'라고 적혀 있고, csv 에서는 그날 8개 구의 행이 없다. 0 이 실제 값인지
      가려진 값인지 확인하지 못했으므로, 이 한 점이 결과를 좌우하는지 본다.
표준오차: HAC(Newey-West), maxlags=7 (일별 자료의 시간적 연관성 고려). 보조로 maxlags=14, 고전적 OLS 표준오차도 기록.

출력: data/processed/regression_results.csv, regression_diagnostics.json, calendar_2023.csv
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson

from common import PROC, build_calendar
from regress_lib import fit

CTRL2 = "C(dow) + C(month)"
CTRL3 = CTRL2 + " + hol + pre_hol + post_hol"

if __name__ == "__main__":
    m = pd.read_csv(PROC / "daily_city.csv", encoding="utf-8-sig")
    cal = pd.DataFrame(build_calendar())
    cal.to_csv(PROC / "calendar_2023.csv", index=False, encoding="utf-8-sig")
    df = m.merge(cal, on="일자", validate="1:1")
    df["vol10"] = df["vol"] / 1e5
    assert len(df) == 365 and df["cost"].notna().all()

    wk = df[df["dow"] < 5].copy()
    ordinary = wk[(wk["hol"] == 0) & (wk["pre_hol"] == 0) & (wk["post_hol"] == 0)]
    trim = wk[wk["vol"] > wk["vol"].quantile(0.10)]

    specs = [
        ("M1 물량만", df, "cost ~ vol10"),
        ("M2 + 요일 + 월", df, f"cost ~ vol10 + {CTRL2}"),
        ("M3 + 공휴일·연휴 전후 (주 모형)", df, f"cost ~ vol10 + {CTRL3}"),
        ("S1 M3, 평일만", wk, f"cost ~ vol10 + {CTRL3}"),
        ("S2 M2, 평범한 평일만(공휴일·전후 제외)", ordinary, f"cost ~ vol10 + {CTRL2}"),
        ("S3 M2, 평일 물량 하위10% 제외(이전 방식)", trim, f"cost ~ vol10 + {CTRL2}"),
        ("S4 M3, 2023-01-22 제외(물량 0 기록일)", df[df["일자"] != 20230122], f"cost ~ vol10 + {CTRL3}"),
    ]
    rows, fits = [], {}
    for name, d, f in specs:
        r = fit(d, f)
        r14 = fit(d, f, maxlags=14)
        fits[name] = r
        rows.append(dict(모형=name, n=r["n"], 계수_분per10만건=r["coef"], HAC표준오차=r["se"], CI하한=r["lo"], CI상한=r["hi"],
                         p값=r["p"], CI폭=r["hi"] - r["lo"], CI하한_lag14=r14["lo"], CI상한_lag14=r14["hi"],
                         고전SE=r["se_ols"], R2=r["r2"], 보정R2=r["adj_r2"]))
    res = pd.DataFrame(rows)
    res.to_csv(PROC / "regression_results.csv", index=False, encoding="utf-8-sig")

    # 진단: 주 모형(M3)
    main = fits["M3 + 공휴일·연휴 전후 (주 모형)"]["model"]
    resid = main.resid
    lb = acorr_ljungbox(resid, lags=[7], return_df=True)
    dummies = fits["M3 + 공휴일·연휴 전후 (주 모형)"]["names"]
    X = df.assign(const=1.0)
    # 물량 변동 중 달력 변수로 설명되지 않는 부분(식별에 쓰이는 변동)
    aux = sm.OLS.from_formula(f"vol10 ~ {CTRL3}", data=df).fit()
    diag = dict(
        n=int(main.nobs),
        durbin_watson_M3=float(durbin_watson(resid)),
        ljungbox_lag7_p_M3=float(lb["lb_pvalue"].iloc[0]),
        resid_lag1_autocorr_M3=float(pd.Series(resid).autocorr(1)),
        vol10_std=float(df["vol10"].std()),
        vol10_residual_std_after_calendar=float(aux.resid.std()),
        vol10_share_explained_by_calendar=float(aux.rsquared),
        hol_coef_M3=float(main.params["hol"]), pre_hol_coef_M3=float(main.params["pre_hol"]),
        post_hol_coef_M3=float(main.params["post_hol"]),
        cost_mean=float(df["cost"].mean()), cost_std=float(df["cost"].std()),
        n_hol=int(df["hol"].sum()), n_pre=int(df["pre_hol"].sum()), n_post=int(df["post_hol"].sum()),
    )
    json.dump(diag, open(PROC / "regression_diagnostics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(res.round(3).to_string(index=False))
    print(json.dumps(diag, ensure_ascii=False, indent=1))
    