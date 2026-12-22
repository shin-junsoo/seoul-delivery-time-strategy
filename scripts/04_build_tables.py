"""04. 분석용 표 생성: 비용표, 시간대 격차, 도로유형/요일 곡선, 물량 결합, 우선 대응 매트릭스.

핵심 지표
  cost(분/10km) = 600 * sum(d/v) / sum(d)   (거리 가중 조화평균 기반, 값이 클수록 느림)
  업무시간 격차% = (업무시간 최대 cost / 업무시간 최소 cost - 1) * 100   (업무시간 = 컬럼 라벨 09~18시)

출력 (data/processed):
  cost_gu_hour.csv    period(2023 연간, 2023-01.., 2024-10), gu, h, cost
  gap_by_gu.csv       구별 업무시간 격차(월별/연간/2024-10), 낮 평균 cost, 업무내 최적/최악 시각
  city_curve.csv      period, h, cost (서울 전체)
  roadtype_curve.csv  type, h, cost (2023 연간, 평일)
  daytype_curve.csv   daytype, h, cost (2023 연간, 평일 vs 주말·휴일)
  vol_gu_daily.csv    일자, gu, vol (OD_SIDO_SEOULGU 기준: 서울 포함 전 시도 -> 서울 구 도착 물량)
  vol_share.csv       gu, vol_2023, 비중%
  daily_city.csv      일자, vol, cost, dow, month  (일별 서울 전체 물량과 업무시간 cost)
  join_gu_corr.csv    구별 물량-속도 상관 (구, 요일 평균 제거 후)
  join_dow.csv        요일별 평균 물량과 cost
  stats.json          재현성/결합 분석 요약 통계
  priority.csv        우선 대응 매트릭스(물량 비중 x 시간대 격차)
"""
import json
import glob

import numpy as np
import pandas as pd
from common import RAW, PROC, WORK_HOURS, PERIODS_2023


def cost(df, by):
    g = df.groupby(by)[["t", "w"]].sum()
    return 600 * g["t"] / g["w"]


if __name__ == "__main__":
    ag = pd.read_csv(PROC / "agg_gu_hour.csv", encoding="utf-8-sig")
    ar = pd.read_csv(PROC / "agg_roadtype_hour.csv", encoding="utf-8-sig")
    ad = pd.read_csv(PROC / "agg_daytype_hour.csv", encoding="utf-8-sig")
    stats = {}

    # ---- 구 x 시간 비용표 -------------------------------------------------
    a23 = ag[ag["period"].isin(PERIODS_2023)].assign(period="2023")
    allp = pd.concat([a23, ag])
    c = cost(allp, ["period", "gu", "h"]).rename("cost").reset_index()
    c.to_csv(PROC / "cost_gu_hour.csv", index=False, encoding="utf-8-sig")
    W = lambda x: x[x["h"].isin(WORK_HOURS)]  # noqa: E731

    # ---- 구별 업무시간 격차 ----------------------------------------------
    gaps = {}
    for p, d in c.groupby("period"):
        w = W(d).pivot(index="gu", columns="h", values="cost")
        gaps[p] = (w.max(axis=1) / w.min(axis=1) - 1) * 100
    gap = pd.DataFrame(gaps)
    ann = W(c[c["period"] == "2023"]).pivot(index="gu", columns="h", values="cost")
    out = gap.copy()
    out["업무내_최적시"] = ann.idxmin(axis=1)
    out["업무내_최악시"] = ann.idxmax(axis=1)
    out["낮평균cost"] = ann.mean(axis=1)
    out.reset_index().to_csv(PROC / "gap_by_gu.csv", index=False, encoding="utf-8-sig")
    months = [p for p in PERIODS_2023]
    sp = gap[months + ["2023"]].corr(method="spearman")["2023"].drop("2023")
    stats["gap_rank_spearman_month_vs_year"] = dict(min=float(sp.min()), mean=float(sp.mean()), max=float(sp.max()))
    stats["gap_rank_spearman_2023_vs_2024-10"] = float(gap["2023"].corr(gap["2024-10"], method="spearman"))
    stats["gap_monthly_std_mean_pp"] = float(gap[months].std(axis=1).mean())
    stats["work_worst_hour_counts_2023"] = {int(k): int(v) for k, v in out["업무내_최악시"].value_counts().items()}

    # ---- 서울 전체 곡선, 도로유형, 평일/주말 -----------------------------
    cc = pd.concat([ag.assign(period=ag["period"]), a23])
    city = cost(cc, ["period", "h"]).rename("cost").reset_index()
    city.to_csv(PROC / "city_curve.csv", index=False, encoding="utf-8-sig")
    rows = []
    for p in ["2023"] + PERIODS_2023 + ["2024-10"]:
        d = city[city["period"] == p].set_index("h")["cost"]
        wd = d[WORK_HOURS]
        rows.append(dict(period=p, 최저시=int(d.idxmin()), 최저=d.min(), 최고시=int(d.idxmax()), 최고=d.max(),
                         전일격차=(d.max() / d.min() - 1) * 100, 업무격차=(wd.max() / wd.min() - 1) * 100,
                         업무최고시=int(wd.idxmax()), cost13=d[13], cost18=d[18]))
    pd.DataFrame(rows).to_csv(PROC / "city_metrics.csv", index=False, encoding="utf-8-sig")

    r23 = ar[ar["period"].isin(PERIODS_2023)]
    cost(r23, ["type", "h"]).rename("cost").reset_index().to_csv(PROC / "roadtype_curve.csv", index=False, encoding="utf-8-sig")
    d23 = ad[ad["period"].isin(PERIODS_2023)]
    cost(d23, ["daytype", "h"]).rename("cost").reset_index().to_csv(PROC / "daytype_curve.csv", index=False, encoding="utf-8-sig")

    # ---- 생활물류 ---------------------------------------------------------
    # 주의: OD_SIDO_SEOULGU(시도 -> 서울 구)의 송하인에는 17개 시도 전체가 들어 있고 서울특별시도 포함된다.
    #       즉 이 파일 하나로 서울 도착 총량이 완성된다. OD_SEOULGU(서울 구 -> 서울 구)는 이 중 서울발을
    #       구 단위로 쪼갠 것과 같은 물량이므로 두 파일을 더하면 서울발이 두 번 들어간다(과거에 그렇게 합산했던 오류).
    #       따라서 구별 수요는 OD_SIDO_SEOULGU 만 사용하고, OD_SEOULGU 는 서울발 교차 검증에만 쓴다.
    def read_logistics(tag):
        out = []
        for f in sorted(glob.glob(str(RAW / "logistics" / f"{tag}_2023*.csv"))):
            x = pd.read_csv(f, encoding="cp949")
            v = [k for k in x.columns if k.startswith("대분류")]
            x["vol"] = x[v].sum(axis=1)
            out.append(x[["배송년월일", "송하인_시명", "수하인_구명", "vol"]])
        return pd.concat(out)

    sido, seo = read_logistics("OD_SIDO_SEOULGU"), read_logistics("OD_SEOULGU")
    vd = sido.groupby(["배송년월일", "수하인_구명"])["vol"].sum().reset_index()
    vd.columns = ["일자", "gu", "vol"]
    vd.to_csv(PROC / "vol_gu_daily.csv", index=False, encoding="utf-8-sig")
    vs = vd.groupby("gu")["vol"].sum()
    pd.DataFrame({"gu": vs.index, "vol_2023": vs.values, "비중%": (vs / vs.sum() * 100).values})         .sort_values("vol_2023", ascending=False).to_csv(PROC / "vol_share.csv", index=False, encoding="utf-8-sig")
    seoul_origin = sido.loc[sido["송하인_시명"] == "서울특별시", "vol"].sum()
    stats["vol_2023_total"] = int(vs.sum())
    stats["vol_from_seoul_share_pct"] = float(seoul_origin / sido["vol"].sum() * 100)
    stats["vol_seoul_origin_in_sido"] = int(seoul_origin)
    stats["vol_seoulgu_dataset_total"] = int(seo["vol"].sum())
    stats["vol_seoul_overlap_ratio"] = float(seoul_origin / seo["vol"].sum())   # 1에 가까울수록 두 파일이 같은 물량

    # ---- 물량 x 속도 결합 -------------------------------------------------
    dg = pd.read_csv(PROC / "daily_gu_work.csv", encoding="utf-8-sig")
    dg = dg[dg["일자"] // 10000 == 2023]
    dc = dg.groupby("일자")[["t", "w"]].sum()
    dc["cost"] = 600 * dc["t"] / dc["w"]
    tot = vd.groupby("일자")["vol"].sum()
    m = dc[["cost"]].join(tot).dropna().reset_index()
    m["dt"] = pd.to_datetime(m["일자"].astype(str))
    m["dow"] = m["dt"].dt.dayofweek
    m["month"] = m["dt"].dt.month
    m.drop(columns="dt").to_csv(PROC / "daily_city.csv", index=False, encoding="utf-8-sig")
    stats["join_n_days"] = int(len(m))
    stats["join_corr_all"] = float(m["vol"].corr(m["cost"]))
    wk = m[(m["dow"] < 5) & (m["vol"] > m[m["dow"] < 5]["vol"].quantile(0.1))].copy()
    stats["join_corr_weekday_trim"] = float(wk["vol"].corr(wk["cost"]))
    wk["v"] = wk["vol"] - wk.groupby("dow")["vol"].transform("mean")
    wk["c"] = wk["cost"] - wk.groupby("dow")["cost"].transform("mean")
    stats["join_corr_dow_controlled"] = float(wk["v"].corr(wk["c"]))
    stats["join_slope_min_per_100k"] = float(np.polyfit(wk["v"] / 1e5, wk["c"], 1)[0])
    m.groupby("dow").agg(vol=("vol", "mean"), cost=("cost", "mean"), n=("vol", "size")).reset_index() \
        .to_csv(PROC / "join_dow.csv", index=False, encoding="utf-8-sig")

    q = dg.assign(cost=600 * dg["t"] / dg["w"]).merge(vd, on=["일자", "gu"])
    q["dow"] = pd.to_datetime(q["일자"].astype(str)).dt.dayofweek
    q = q[q["dow"] < 5]
    q = q[q["vol"] > q["vol"].quantile(0.1)].copy()
    q["v"] = q["vol"] - q.groupby(["gu", "dow"])["vol"].transform("mean")
    q["c"] = q["cost"] - q.groupby(["gu", "dow"])["cost"].transform("mean")
    stats["join_corr_gu_dow_controlled"] = float(q["v"].corr(q["c"]))
    gc = q.groupby("gu").apply(lambda g: g["v"].corr(g["c"]), include_groups=False).rename("corr").reset_index()
    gc.to_csv(PROC / "join_gu_corr.csv", index=False, encoding="utf-8-sig")

    # ---- 우선 대응 매트릭스 ----------------------------------------------
    share = pd.read_csv(PROC / "vol_share.csv", encoding="utf-8-sig").set_index("gu")["비중%"]
    pr = pd.DataFrame({"업무격차%": gap["2023"], "물량비중%": share, "낮평균cost": out["낮평균cost"],
                       "월별변동pp": gap[months].std(axis=1)})
    gx, vx = pr["업무격차%"].median(), pr["물량비중%"].median()
    pr["분류"] = np.select(
        [(pr["업무격차%"] >= gx) & (pr["물량비중%"] >= vx), (pr["업무격차%"] >= gx), (pr["물량비중%"] >= vx)],
        ["1순위(격차 큼·물량 큼)", "시간 민감(격차 큼·물량 작음)", "물량 중심(격차 작음·물량 큼)"], "후순위")
    pr.reset_index(names="gu").to_csv(PROC / "priority.csv", index=False, encoding="utf-8-sig")
    stats["priority_median_gap"] = float(gx)
    stats["priority_median_share"] = float(vx)

    json.dump(stats, open(PROC / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
