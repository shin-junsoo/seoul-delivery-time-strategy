"""배송 순회 시뮬레이터 핵심 로직 (앱과 scripts/06_simulation.py 가 함께 사용).

모델 (모두 가정이며 README/REPORT 의 '한계' 절 참고)
  - 기사 1명이 인접한 구 K개를 하루에 한 번씩 순회한다.
  - 하루 총 배송 건수 N을 구별 도착 물량 비중으로 나눈다. n_i = N * share_i / sum(share)
  - 구 내 주행거리 L_i = 1.3 * 0.7124 * sqrt(n_i * A_i)  (km)
        0.7124*sqrt(n*A): 면적 A 안에 무작위로 흩어진 n개 점을 도는 최단경로 길이의 근사(Beardwood-Halton-Hammersley),
        1.3: 도로 우회계수 (OSRM 구 중심점 간 평균 우회계수 1.30)
  - 구 내 정차 시간 = n_i * s(분/건)
  - 구 간 이동: OSRM 도로 거리(km), 속도는 출발/도착 구 비용의 평균
  - 시간대별 속도: 구별 cost(분/10km) 표. 컬럼 라벨 h는 (h-1)~h시 구간(패턴으로 추정 후 작성자 확인)
"""
import itertools
import math

import numpy as np
import pandas as pd

BHH = 0.7124
CIRCUITY = 1.3


def hour_index(clock: float) -> int:
    """시각(시, 실수) -> 비용표 열 인덱스. 컬럼 h(1~24)는 (h-1)~h시 구간이므로 int(clock)+1 번째 열."""
    return min(max(int(clock) + 1, 1), 24) - 1


def build_adjacency(geo: pd.DataFrame) -> dict:
    return {r.구: {x for x in str(r.인접).split(",") if x and x != "nan"} for r in geo.itertuples()}


def connected_subsets(adj: dict, k: int):
    out = set()

    def grow(cur, front, seen):
        if len(cur) == k:
            out.add(frozenset(cur))
            return
        for f in list(front):
            nc = cur | {f}
            key = frozenset(nc)
            if key in seen:
                continue
            seen.add(key)
            grow(nc, (front | adj[f]) - nc, seen)

    for d in adj:
        grow({d}, set(adj[d]), set())
    return [sorted(s) for s in out]


class World:
    """구 목록과 면적, 도로 거리, 물량 비중, 시간대별 비용표를 묶어 둔 객체."""

    def __init__(self, cost_wide: pd.DataFrame, road_km: pd.DataFrame, geo: pd.DataFrame, share: pd.Series, same_day=False):
        self.same_day = same_day
        self.names = list(cost_wide.index)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.cm = cost_wide.loc[self.names].reindex(columns=range(1, 25)).values  # (25, 24) 분/10km
        if not np.isfinite(self.cm).all() or (self.cm <= 0).any():
            raise ValueError("01~24시 교통값은 모두 유효한 양수여야 합니다.")
        self.rk = road_km.loc[self.names, self.names].values
        self.area = geo.set_index("구").loc[self.names, "면적km2"].values
        self.share = share.reindex(self.names).values
        self.adj = build_adjacency(geo)

    def workload(self, ids, n_total, s):
        sh = self.share[ids] / self.share[ids].sum()
        n = n_total * sh
        L = CIRCUITY * BHH * np.sqrt(n * self.area[ids])
        return n, L, n * s

    def run(self, order, start, ids_load, with_trace=False):
        """order: 구 인덱스 순서. ids_load: dict idx -> (L_km, svc_min). 총 주행(분), 종료 시각 반환."""
        cm, rk = self.cm, self.rk
        if self.same_day and not 0 <= start < 24:
            raise ValueError("출발 시각은 당일 00~24시 안이어야 합니다.")
        clock, drive, prev, trace = start, 0.0, None, []
        for d in order:
            L, svc = ids_load[d]
            tr = 0.0
            if prev is not None:
                k = hour_index(clock)
                tr = rk[prev, d] / 10 * (cm[prev, k] + cm[d, k]) / 2
                drive += tr
                clock += tr / 60
            if self.same_day and clock >= 24:
                return (math.inf, math.inf, []) if with_trace else (math.inf, math.inf)
            arrive = clock
            if self.same_day and clock + svc / 60 > 24:
                return (math.inf, math.inf, []) if with_trace else (math.inf, math.inf)
            t = L / 10 * cm[d, hour_index(clock + svc / 120)]
            drive += t
            clock += (svc + t) / 60
            if self.same_day and clock > 24:
                return (math.inf, math.inf, []) if with_trace else (math.inf, math.inf)
            if with_trace:
                trace.append(dict(구=self.names[d], 도착=arrive, 이동분=tr, 구내주행분=t, 정차분=svc, 완료=clock))
            prev = d
        return (drive, clock, trace) if with_trace else (drive, clock)

    def evaluate(self, names, n_total, s, start=9.0):
        """선택한 구들에 대한 순서별 결과. 거리 최소 순서, 최적 순서, 무작위 평균, 최악을 비교한다."""
        ids = [self.idx[n] for n in names]
        n, L, svc = self.workload(ids, n_total, s)
        load = {i: (L[j], svc[j]) for j, i in enumerate(ids)}
        perms = list(itertools.permutations(ids))
        res = [self.run(p, start, load) for p in perms]
        excluded = sum(not math.isfinite(r[0]) for r in res)
        if self.same_day:
            feasible = [(p, r) for p, r in zip(perms, res) if math.isfinite(r[0])]
            if not feasible:
                raise ValueError("자정까지 완료할 수 있는 방문 순서가 없습니다. 건수·정차시간을 줄이거나 출발을 앞당겨 주세요.")
            perms, res = map(list, zip(*feasible))
        dr = np.array([r[0] for r in res])
        dist = [sum(self.rk[p[i], p[i + 1]] for i in range(len(p) - 1)) for p in perms]
        ib, io, iw = int(np.argmin(dist)), int(np.argmin(dr)), int(np.argmax(dr))
        return dict(perms=perms, drive=dr, finish=np.array([r[1] for r in res]), ib=ib, io=io, iw=iw, load=load, excluded=excluded,
                    n=dict(zip(names, n)), L=dict(zip(names, L)), svc=dict(zip(names, svc)))

    def start_curve(self, names, n_total, s, starts):
        ids = [self.idx[n] for n in names]
        n, L, svc = self.workload(ids, n_total, s)
        load = {i: (L[j], svc[j]) for j, i in enumerate(ids)}
        perms = list(itertools.permutations(ids))
        rows = []
        for st in starts:
            best = min((self.run(p, float(st), load) + (p,) for p in perms), key=lambda x: x[0])
            if not math.isfinite(best[0]):
                rows.append(dict(시작=st, 주행분=np.nan, 종료=np.nan, 근무시간=np.nan))
                continue
            rows.append(dict(시작=st, 주행분=best[0], 종료=best[1], 근무시간=best[1] - st))
        return pd.DataFrame(rows)
