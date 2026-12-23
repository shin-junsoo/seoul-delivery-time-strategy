"""13. 방문 순서와 출발 시각의 효과를 나눠서 비교한다.

비교하는 방문 순서 (구 K개의 모든 순열을 계산한 뒤 고름)
  아무순서 : 가능한 모든 순서의 주행시간 평균
  거리순서 : 구 간 도로 거리 합이 가장 짧은 순서 (교통 무시)
  최적순서 : 그 출발 시각에서 주행시간이 가장 짧은 순서 (교통 반영). 06번의 s6 은 이 순서 기준

결과
  order_start_base.csv : 기준 시나리오(K=4, N=80, s=3)의 출발 시각(4~13시)별 평균 주행분
  order_start_grid.csv : 가정 격자 48개 조합별 효과(%). 음수 = 단축. 구 묶음마다 변화율을 구한 뒤 평균

실제 배송 기록으로 검증하지 않은 가정 기반 비교다. 5개 구 이상은 계산하지 않았다.
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from common import PROC  # noqa: E402
from sim_core import connected_subsets  # noqa: E402

_spec = importlib.util.spec_from_file_location("sim06", Path(__file__).with_name("06_simulation.py"))
sim06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim06)


def drives(w, subs, n_total, s, starts):
    """구 묶음(행) x (출발 시각, 순서) 주행분 표."""
    rows = []
    for S in subs:
        r = {}
        for st in starts:
            e = w.evaluate(S, n_total, s, float(st))
            r[st, "아무순서"] = e["drive"].mean()
            r[st, "거리순서"] = e["drive"][e["ib"]]
            r[st, "최적순서"] = e["drive"][e["io"]]
        rows.append(r)
    return pd.DataFrame(rows)


def change(d, new, old):
    """old 대비 new 의 주행시간 변화율(%). 묶음별 변화율의 평균."""
    return ((d[new] / d[old] - 1) * 100).mean()


if __name__ == "__main__":
    w = sim06.load_world("2023")
    subs = {k: sorted(connected_subsets(w.adj, k)) for k in (2, 3, 4)}

    starts = range(4, 14)
    d = drives(w, subs[4], 80, 3, starts)
    base = pd.DataFrame([{"출발": st, **{o: d[st, o].mean() for o in ("아무순서", "거리순서", "최적순서")},
                          "거리순서_9시대비%": change(d, (st, "거리순서"), (9, "거리순서")),
                          "거리순서_아무순서9시대비%": change(d, (st, "거리순서"), (9, "아무순서"))} for st in starts])
    base.to_csv(PROC / "order_start_base.csv", index=False, encoding="utf-8-sig")

    g06 = pd.read_csv(PROC / "grid_results.csv", encoding="utf-8-sig")
    rows = []
    for r in g06.itertuples():
        x = drives(w, subs[r.K], r.N, r.s, (6, 9))
        rows.append({"K": r.K, "N": r.N, "s": r.s, "실현": r.실현,
                     "순서만": change(x, (9, "거리순서"), (9, "아무순서")),
                     "출발만": change(x, (6, "아무순서"), (9, "아무순서")),
                     "순서와출발": change(x, (6, "거리순서"), (9, "아무순서")),
                     "거리순서에서_6시": change(x, (6, "거리순서"), (9, "거리순서")),
                     "최적순서에서_6시": change(x, (6, "최적순서"), (9, "최적순서"))})
    g = pd.DataFrame(rows)
    if (g["최적순서에서_6시"] - g06["s6"]).abs().max() > 1e-6:
        raise SystemExit("06번 결과(grid_results.csv의 s6)와 다릅니다. 06번을 다시 실행하세요.")
    g.to_csv(PROC / "order_start_grid.csv", index=False, encoding="utf-8-sig")

    real = g[g["실현"]]
    print(base.round(1).to_string(index=False))
    print(f"\n현실적 {len(real)}개 조합 평균(%)")
    print(real.drop(columns=["K", "N", "s", "실현"]).agg(["mean", "min", "max"]).round(1).to_string())
    print("\n구 수별 평균(%)")
    t = real.groupby("K")[["순서만", "출발만", "순서와출발"]].mean().round(1)
    t["조합수"] = real.groupby("K").size()
    t["순서 우세"] = (real["순서만"] < real["출발만"]).groupby(real["K"]).sum()
    print(t.to_string())
    print(f"\n거리 순서에서 6시 출발이 더 오래 걸린 조합: 전체 {(g['거리순서에서_6시'] > 0).sum()}/{len(g)}, 현실적 {(real['거리순서에서_6시'] > 0).sum()}/{len(real)}")
