"""시뮬레이터(sim_core) 검증 테스트.

실행:  python -m unittest discover -s tests -v

무엇을 검증하나
  1. 극단·단순 조건에서 결과가 해석적으로 맞는지 (속도 균일, 구 1개, 건수 0 근처, 손계산 가능한 2개 구)
  2. 시간 의존 비용이 실제로 반영되는지 (한 구·한 시간대만 비싸게 만든 인공 사례)
  3. 항상 성립해야 하는 성질 (최적 <= 거리 최소 순서, 시작시간 곡선 = 순서 전수 탐색 최솟값 등)
  4. 실데이터 월드에서의 불변식 (인접 묶음의 개수/연결성, 면적 합 등)
"""
import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim_core import World, hour_index, connected_subsets, BHH, CIRCUITY  # noqa: E402

P = ROOT / "data" / "processed"


def synthetic_world(cost_fn, names=("A", "B", "C"), area=(20.0, 30.0, 10.0), share=(5.0, 3.0, 2.0), km=None):
    """작은 인공 세계. cost_fn(name, hour_label) -> 분/10km."""
    cost = pd.DataFrame({h: [cost_fn(n, h) for n in names] for h in range(1, 25)}, index=list(names))
    k = len(names)
    if km is None:
        km = np.array([[0 if i == j else 8.0 + 3 * abs(i - j) for j in range(k)] for i in range(k)], float)
    road = pd.DataFrame(km, index=names, columns=names)
    geo = pd.DataFrame({"구": list(names), "면적km2": list(area), "인접": [",".join(x for x in names if x != n) for n in names]})
    return World(cost, road, geo, pd.Series(share, index=names))


class HourIndexTest(unittest.TestCase):
    def test_mapping(self):
        # 컬럼 h는 (h-1)~h시 구간. 8시 정각~8시 59분은 08~09시 구간 = 컬럼 9 = 인덱스 8
        self.assertEqual(hour_index(0.0), 0)
        self.assertEqual(hour_index(8.0), 8)
        self.assertEqual(hour_index(8.99), 8)
        self.assertEqual(hour_index(9.0), 9)
        self.assertEqual(hour_index(23.99), 23)

    def test_clamped(self):
        self.assertEqual(hour_index(24.5), 23)
        self.assertEqual(hour_index(30), 23)
        self.assertEqual(hour_index(-1), 0)


class FlatCostTest(unittest.TestCase):
    """모든 시간대·구의 속도가 같으면 시간 반영은 아무 효과가 없어야 한다."""

    def setUp(self):
        self.c = 30.0
        self.w = synthetic_world(lambda n, h: self.c)

    def test_no_order_effect_vs_distance_min(self):
        e = self.w.evaluate(["A", "B", "C"], 60, 3, 9.0)
        # 균일 비용이면 주행시간 = (구 내 거리 + 구 간 이동거리)/10*c → 이동거리 최소 순서가 곧 주행 최소
        self.assertAlmostEqual(e["drive"][e["io"]], e["drive"][e["ib"]], places=9)

    def test_start_time_irrelevant(self):
        sc = self.w.start_curve(["A", "B", "C"], 60, 3, [5, 9, 14])
        self.assertTrue(np.allclose(sc["주행분"], sc["주행분"].iloc[0]))

    def test_drive_matches_closed_form(self):
        names = ["A", "B"]
        N, s = 40, 2.0
        e = self.w.evaluate(names, N, s, 9.0)
        ids = [self.w.idx[n] for n in names]
        sh = self.w.share[ids] / self.w.share[ids].sum()
        n = N * sh
        L = CIRCUITY * BHH * np.sqrt(n * self.w.area[ids])
        for p, d in zip(e["perms"], e["drive"]):
            expect = (L.sum() + self.w.rk[p[0], p[1]]) / 10 * self.c
            self.assertAlmostEqual(d, expect, places=9)

    def test_finish_time_closed_form(self):
        names = ["A", "B"]
        N, s, start = 40, 2.0, 9.0
        e = self.w.evaluate(names, N, s, start)
        ids = [self.w.idx[n] for n in names]
        n = N * self.w.share[ids] / self.w.share[ids].sum()
        svc_total = float((n * s).sum())
        for d, f in zip(e["drive"], e["finish"]):
            self.assertAlmostEqual(f, start + (svc_total + d) / 60, places=9)


class SingleDistrictTest(unittest.TestCase):
    def test_one_district(self):
        w = synthetic_world(lambda n, h: 25.0)
        e = w.evaluate(["B"], 30, 1.0, 9.0)
        L = CIRCUITY * BHH * math.sqrt(30 * 30.0)  # 한 구에 전량, 면적 30km2
        self.assertEqual(len(e["perms"]), 1)
        self.assertAlmostEqual(e["drive"][0], L / 10 * 25.0, places=9)


class NearZeroWorkloadTest(unittest.TestCase):
    def test_only_transfers_remain(self):
        w = synthetic_world(lambda n, h: 20.0)
        # 구 내 거리는 sqrt(건수)에 비례하므로 0으로 수렴하려면 건수를 매우 작게 잡아야 한다(1e-9 → 약 1e-4km 남음)
        e = w.evaluate(["A", "B"], 1e-24, 0.0, 9.0)
        a, b = w.idx["A"], w.idx["B"]
        expect = min(w.rk[a, b], w.rk[b, a]) / 10 * 20.0
        self.assertAlmostEqual(e["drive"].min(), expect, places=6)


class TimeDependenceTest(unittest.TestCase):
    """한 구가 한 시간대에만 비쌀 때, 최적 순서와 시작 시간이 그 시간을 피해야 한다."""

    def setUp(self):
        # 구 A는 08~09시 구간(컬럼 9)에만 60분/10km, 나머지는 모두 20분/10km
        self.w = synthetic_world(lambda n, h: 60.0 if (n == "A" and h == 9) else 20.0, names=("A", "B"),
                                 area=(10.0, 10.0), share=(1.0, 1.0))

    def test_run_by_hand(self):
        # 시작 8:00, 순서 A->B, 구 내 주행 10km, 정차 0, 구 간 이동 rk
        a, b = self.w.idx["A"], self.w.idx["B"]
        load = {a: (10.0, 0.0), b: (10.0, 0.0)}
        drive, finish = self.w.run((a, b), 8.0, load)
        t_a = 10 / 10 * 60.0                       # 8시 정각 → 컬럼 9(08~09시): A는 60분/10km
        clock = 8.0 + t_a / 60                     # 9.0
        k = hour_index(clock)                      # 컬럼 10(09~10시): 모두 20
        tr = self.w.rk[a, b] / 10 * 20.0
        t_b = 10 / 10 * 20.0
        self.assertAlmostEqual(drive, t_a + tr + t_b, places=9)
        self.assertAlmostEqual(finish, 8.0 + (t_a + tr + t_b) / 60, places=9)
        self.assertEqual(k, 9)

    def test_visiting_expensive_district_later_is_better(self):
        a, b = self.w.idx["A"], self.w.idx["B"]
        load = {a: (10.0, 0.0), b: (10.0, 0.0)}
        d_ab, _ = self.w.run((a, b), 8.0, load)   # A를 비싼 시간(8~9시)에 방문
        d_ba, _ = self.w.run((b, a), 8.0, load)   # B 먼저, A는 9시 이후 방문
        self.assertLess(d_ba, d_ab)

    def test_evaluate_picks_cheaper_order(self):
        e = self.w.evaluate(["A", "B"], 20, 0.0, 8.0)
        self.assertEqual(self.w.names[e["perms"][e["io"]][0]], "B")

    def test_start_curve_avoids_expensive_hour(self):
        sc = self.w.start_curve(["A", "B"], 20, 0.0, [8, 9, 10]).set_index("시작")
        # 8시에 시작하면 A 또는 B를 먼저 하더라도 08~09시 구간에 A 구간이 걸릴 수 있다. 9시 이후 시작이 더 싸거나 같아야 한다.
        self.assertLessEqual(sc.loc[9, "주행분"], sc.loc[8, "주행분"] + 1e-9)
        self.assertAlmostEqual(sc.loc[9, "주행분"], sc.loc[10, "주행분"], places=9)


class PropertyTest(unittest.TestCase):
    """실데이터에서 항상 성립해야 하는 성질."""

    @classmethod
    def setUpClass(cls):
        c = pd.read_csv(P / "cost_gu_hour.csv", encoding="utf-8-sig")
        wide = c[c["period"] == "2023"].pivot(index="gu", columns="h", values="cost")
        rk = pd.read_csv(P / "road_km.csv", index_col=0, encoding="utf-8-sig")
        share = pd.read_csv(P / "vol_share.csv", encoding="utf-8-sig").set_index("gu")["비중%"]
        cls.w = World(wide, rk, pd.read_csv(P / "gu_geo.csv", encoding="utf-8-sig"), share)

    def test_optimal_never_worse_than_distance_min(self):
        for S in connected_subsets(self.w.adj, 3):
            e = self.w.evaluate(S, 80, 3, 9.0)
            self.assertLessEqual(e["drive"][e["io"]], e["drive"][e["ib"]] + 1e-9, S)
            self.assertLessEqual(e["drive"][e["io"]], e["drive"][e["iw"]] + 1e-9, S)

    def test_start_curve_equals_brute_force(self):
        S = ["강남구", "서초구", "송파구"]
        sc = self.w.start_curve(S, 80, 3, [7, 9])
        ids = [self.w.idx[n] for n in S]
        n, L, svc = self.w.workload(ids, 80, 3)
        load = {i: (L[j], svc[j]) for j, i in enumerate(ids)}
        for st, d in zip(sc["시작"], sc["주행분"]):
            best = min(self.w.run(p, float(st), load)[0] for p in itertools.permutations(ids))
            self.assertAlmostEqual(d, best, places=9)

    def test_workload_sums_to_total(self):
        ids = [self.w.idx[n] for n in ["강남구", "서초구", "송파구", "강동구"]]
        n, L, svc = self.w.workload(ids, 100, 2.5)
        self.assertAlmostEqual(float(n.sum()), 100.0, places=9)
        self.assertAlmostEqual(float(svc.sum()), 250.0, places=9)

    def test_intra_distance_scales_with_sqrt(self):
        ids = [self.w.idx["강남구"]]
        _, L1, _ = self.w.workload(ids, 50, 1)
        _, L2, _ = self.w.workload(ids, 200, 1)
        self.assertAlmostEqual(float(L2[0] / L1[0]), 2.0, places=9)  # n이 4배 → 거리 2배

    def test_more_service_time_never_shortens_finish(self):
        S = ["강남구", "서초구"]
        f1 = self.w.evaluate(S, 80, 1.0, 9.0)["finish"].min()
        f2 = self.w.evaluate(S, 80, 4.0, 9.0)["finish"].min()
        self.assertGreater(f2, f1)

    def test_subset_counts_and_connectivity(self):
        edges = sum(len(v) for v in self.w.adj.values()) // 2
        self.assertEqual(len(connected_subsets(self.w.adj, 1)), 25)
        self.assertEqual(len(connected_subsets(self.w.adj, 2)), edges)
        for S in connected_subsets(self.w.adj, 4)[:100]:
            seen, stack = set(), [S[0]]
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                stack += [y for y in self.w.adj[x] if y in S]
            self.assertEqual(len(seen), 4)

    def test_adjacency_symmetric(self):
        for a, ns in self.w.adj.items():
            for b in ns:
                self.assertIn(a, self.w.adj[b])

    def test_geo_and_distance_sanity(self):
        self.assertAlmostEqual(float(self.w.area.sum()), 604.1, delta=1.0)   # 서울 면적 약 605km2
        self.assertTrue(np.allclose(np.diag(self.w.rk), 0))
        off = self.w.rk[~np.eye(25, dtype=bool)]
        self.assertTrue((off > 0).all())
        self.assertLess(off.max(), 60)

    def test_cost_table_plausible(self):
        self.assertTrue(((self.w.cm > 10) & (self.w.cm < 60)).all())         # 10km에 10~60분 = 10~60km/h


if __name__ == "__main__":
    unittest.main()
