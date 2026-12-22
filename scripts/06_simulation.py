"""06. 시뮬레이션 실행: (a) 가정 격자 민감도, (b) 기간별 재현성, (c) 클러스터별 결과.

(a) grid_results.csv : K(구 수) x N(하루 배송 건수) x s(건당 정차 분)  - 2023 연간 평일 비용표
(b) repro_sim.csv    : 기준 시나리오(K=4, N=80, s=3)를 2024-10, 2023 연간, 2023 월별로 반복
(c) cluster_base.csv : 기준 시나리오에서 구 묶음별 순서 최적화 절감과 시작시간 효과

지표
  순서절감%  = 1 - (교통 반영 최적 순서의 주행시간 / 거리 최소 순서의 주행시간)   (9시 시작 기준)
  6시/13시 효과% = 6시(13시) 시작 최적 주행시간 / 9시 시작 최적 주행시간 - 1
  실현 가능 조합: 9시 시작 기준 근무시간 10시간 이하
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_core import World, connected_subsets  # noqa: E402
from common import PROC  # noqa: E402


def load_world(period):
    c = pd.read_csv(PROC / "cost_gu_hour.csv", encoding="utf-8-sig")
    wide = c[c["period"] == period].pivot(index="gu", columns="h", values="cost")
    geo = pd.read_csv(PROC / "gu_geo.csv", encoding="utf-8-sig")
    rk = pd.read_csv(PROC / "road_km.csv", index_col=0, encoding="utf-8-sig")
    share = pd.read_csv(PROC / "vol_share.csv", encoding="utf-8-sig").set_index("gu")["비중%"]
    return World(wide, rk, geo, share)


def cluster_metrics(w, subs, n_total, s):
    rows = []
    for S in subs:
        e = w.evaluate(S, n_total, s, 9.0)
        b1, o1 = e["drive"][e["ib"]], e["drive"][e["io"]]
        sc = w.start_curve(S, n_total, s, [6, 13])
        # 순서절감: 거리 최소 순서 대비 교통 반영 최적 순서의 절감(%)
        # 무작위순서/최악순서: 모든 순서의 평균 / 가장 나쁜 순서가 최적 순서보다 더 걸리는 정도(%)
        rows.append(dict(구="·".join(S), 순서절감=(1 - o1 / b1) * 100, s6=(sc.loc[0, "주행분"] / o1 - 1) * 100,
                         s13=(sc.loc[1, "주행분"] / o1 - 1) * 100, 주행분=o1, 종료=e["finish"][e["io"]],
                         무작위순서=(float(np.mean(e["drive"])) / o1 - 1) * 100, 최악순서=(e["drive"][e["iw"]] / o1 - 1) * 100))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # (a) 격자
    w = load_world("2023")
    rows = []
    for K in (2, 3, 4):
        subs = connected_subsets(w.adj, K)
        for N in (40, 80, 120, 160):
            for s in (1, 2, 3, 5):
                m = cluster_metrics(w, subs, N, s)
                rows.append(dict(K=K, N=N, s=s, 묶음수=len(subs), 순서절감=m["순서절감"].mean(), 최대=m["순서절감"].max(),
                                 s6=m["s6"].mean(), s13=m["s13"].mean(), 주행분=m["주행분"].mean(), 종료=m["종료"].mean(),
                                 무작위순서=m["무작위순서"].mean()))
        print("grid K", K, flush=True)
    g = pd.DataFrame(rows)
    g["근무h"] = g["종료"] - 9
    g["실현"] = g["근무h"] <= 10
    g.to_csv(PROC / "grid_results.csv", index=False, encoding="utf-8-sig")

    # (b) 재현성
    subs4 = connected_subsets(w.adj, 4)
    rows = []
    for p in ["2024-10", "2023"] + [f"2023-{m:02d}" for m in range(1, 13)]:
        wp = load_world(p)
        m = cluster_metrics(wp, subs4, 80, 3)
        rows.append(dict(period=p, 순서절감=m["순서절감"].mean(), 최대=m["순서절감"].max(), s6=m["s6"].mean(),
                         s13=m["s13"].mean(), 주행분=m["주행분"].mean()))
        print("repro", p, flush=True)
    pd.DataFrame(rows).to_csv(PROC / "repro_sim.csv", index=False, encoding="utf-8-sig")

    # (c) 클러스터별
    m = cluster_metrics(w, subs4, 80, 3)
    gap = pd.read_csv(PROC / "gap_by_gu.csv", encoding="utf-8-sig").set_index("gu")["2023"]
    top5 = set(gap.sort_values(ascending=False).head(5).index)
    m["취약구포함"] = m["구"].apply(lambda s: bool(top5 & set(s.split("·"))))
    # 묶음 생성 순서는 실행마다 달라질 수 있어(set) 구 이름순으로 정렬해 저장한다
    m.sort_values("구").to_csv(PROC / "cluster_base.csv", index=False, encoding="utf-8-sig")
    print("top5(업무격차):", sorted(top5))
    print(m.groupby("취약구포함")["순서절감"].agg(["mean", "size"]).round(2))
