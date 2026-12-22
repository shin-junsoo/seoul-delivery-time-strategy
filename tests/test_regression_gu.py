"""구별 회귀(scripts/08_regression_gu.py) 검증 테스트.

확인하는 것: 자료 결합, 1월 22일 처리 시나리오(S1~S3)의 관측 수, 정렬 무관성, 다중검정 보정, 계수 복원.
실행:  python -m unittest discover -s tests -v   (data/processed 필요)
"""
import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import build_calendar  # noqa: E402

gu = importlib.import_module("08_regression_gu")   # 파일명이 숫자로 시작해 import_module 로 불러온다

JAN22 = 20230122
EIGHT = {"강북구", "노원구", "동작구", "서대문구", "용산구", "은평구", "종로구", "중구"}


def tiny_sources():
    """3일 x 2개 구의 작은 속도/물량 표. (20230102, 'B') 물량 행만 없다."""
    days = [20230101, 20230102, 20230103]
    sp = pd.DataFrame([dict(일자=d, gu=g, cost=25.0 + i) for i, d in enumerate(days) for g in ("A", "B")])
    vo = pd.DataFrame([dict(일자=d, gu=g, vol=1000 * (i + 1)) for i, d in enumerate(days) for g in ("A", "B")
                       if not (d == 20230102 and g == "B")])
    return sp, vo


class JoinTest(unittest.TestCase):
    def test_join_reports_missing_volume_rows(self):
        full, drop = gu.join_sources(*tiny_sources())
        self.assertEqual(len(drop), 1)
        self.assertEqual((int(drop.iloc[0]["일자"]), drop.iloc[0]["gu"], drop.iloc[0]["누락"]),
                         (20230102, "B", "물량 자료에 없음"))
        self.assertEqual(len(full), 6)

    def test_join_rejects_duplicate_keys(self):
        sp, vo = tiny_sources()
        with self.assertRaises(Exception):
            gu.join_sources(pd.concat([sp, sp.iloc[[0]]]), vo)

    def test_prep_adds_calendar_and_units(self):
        full, _ = gu.join_sources(*tiny_sources())
        x = gu.prep(full[full["_merge"] == "both"], pd.DataFrame(build_calendar()))
        self.assertEqual(len(x), 5)                                   # 물량 NaN 행은 이미 빠짐
        self.assertTrue((x["vol1"] == x["vol"] / 1e4).all())          # 만 건 단위
        self.assertEqual(int(x.loc[x["일자"] == 20230101, "dow"].iloc[0]), 6)   # 2023-01-01 은 일요일
        self.assertTrue({"hol", "pre_hol", "post_hol", "month"} <= set(x.columns))


class ScenarioTest(unittest.TestCase):
    """tiny 자료로 시나리오 구성을 검증한다. 하루(20230102)에 B 구의 물량이 없다."""

    @classmethod
    def setUpClass(cls):
        cls.full, _ = gu.join_sources(*tiny_sources())
        cls.cal = pd.DataFrame(build_calendar())

    def test_s1_fills_missing_with_zero_and_keeps_others(self):
        s1 = gu.build_scenarios(self.full, self.cal)["S1 누락=0 채움"]
        self.assertEqual(len(s1), 6)
        r = s1[(s1["일자"] == 20230102) & (s1["gu"] == "B")]
        self.assertEqual(float(r["vol"].iloc[0]), 0.0)
        a = s1[(s1["일자"] == 20230102) & (s1["gu"] == "A")]
        self.assertEqual(float(a["vol"].iloc[0]), 2000.0)             # 다른 행은 바뀌지 않음

    def test_s2_drops_only_missing_rows(self):
        s2 = gu.build_scenarios(self.full, self.cal)["S2 누락 제외"]
        self.assertEqual(len(s2), 5)
        self.assertFalse(((s2["일자"] == 20230102) & (s2["gu"] == "B")).any())


class RealDataTest(unittest.TestCase):
    """실제 data/processed 로 시나리오를 만들어 알려진 사실과 대조한다."""

    @classmethod
    def setUpClass(cls):
        sp, vo = gu.load_inputs()
        cls.sp, cls.vo = sp, vo
        cls.full, cls.drop = gu.join_sources(sp, vo)
        cls.sc = gu.build_scenarios(cls.full, pd.DataFrame(build_calendar()))

    def test_dropped_rows_are_the_eight_gu_on_jan22(self):
        self.assertEqual(len(self.drop), 8)
        self.assertEqual(set(self.drop["일자"]), {JAN22})
        self.assertEqual(set(self.drop["gu"]), EIGHT)
        self.assertEqual(set(self.drop["누락"]), {"물량 자료에 없음"})

    def test_no_speed_rows_missing_from_volume_side_reversed(self):
        # 속도 자료에 없는데 물량 자료에만 있는 조합은 없어야 한다
        self.assertFalse((self.full["_merge"] == "right_only").any())

    def test_observation_counts_per_scenario(self):
        n = {k.split()[0]: len(v) for k, v in self.sc.items()}
        self.assertEqual(n["S1"], 25 * 365)
        self.assertEqual(n["S2"], 25 * 365 - 8)
        self.assertEqual(n["S3"], 25 * 364)

    def test_per_gu_counts(self):
        s1, s2, s3 = (self.sc[k] for k in self.sc)
        self.assertTrue((s1.groupby("gu").size() == 365).all())
        c2 = s2.groupby("gu").size()
        self.assertEqual(set(c2[c2 == 364].index), EIGHT)
        self.assertEqual(set(c2[c2 == 365].index), set(c2.index) - EIGHT)
        self.assertTrue((s3.groupby("gu").size() == 364).all())      # S3 는 모든 구의 조건이 같다
        self.assertFalse((s3["일자"] == JAN22).any())

    def test_s1_s3_do_not_change_other_days(self):
        s1, s3 = self.sc["S1 누락=0 채움"], self.sc["S3 1/22 전체 제외(기본)"]
        a = s1[s1["일자"] != JAN22].sort_values(["gu", "일자"]).reset_index(drop=True)
        b = s3.sort_values(["gu", "일자"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(a[["일자", "gu", "cost", "vol"]], b[["일자", "gu", "cost", "vol"]])


class FitTest(unittest.TestCase):
    @staticmethod
    def synthetic_panel(betas, seed=0, noise=0.2):
        """구마다 정답 계수(분/만 건)를 아는 가짜 패널. 2023년 365일."""
        rng = np.random.default_rng(seed)
        cal = pd.DataFrame(build_calendar())
        dt = pd.to_datetime(cal["일자"].astype(str))
        base = cal.assign(dow=dt.dt.dayofweek.values, month=dt.dt.month.values)
        dow_eff = np.array([0, 0.5, 0.6, 0.6, 1.0, -1.0, -3.0])
        out = []
        for g, b in betas.items():
            vol1 = rng.normal(20, 5, len(base))
            y = 25 + b * vol1 + dow_eff[base.dow] - 3 * base.hol + rng.normal(0, noise, len(base))
            out.append(base.assign(gu=g, vol1=vol1, vol=vol1 * 1e4, cost=y))
        return pd.concat(out, ignore_index=True)

    def test_recovers_true_coefficients(self):
        betas = {"A": 0.30, "B": 0.0, "C": -0.10}
        res = gu.run_all(self.synthetic_panel(betas)).set_index("gu")
        for g, b in betas.items():
            self.assertAlmostEqual(res.loc[g, "계수_분per만건"], b, delta=0.03)
            # 95% 구간이 참값을 포함하는지는 단정하지 않는다(약 5% 확률로 벗어나는 것이 정상이라 고정 시드에서도 불안정).
            self.assertLess(res.loc[g, "CI하한"], res.loc[g, "계수_분per만건"])
            self.assertGreater(res.loc[g, "CI상한"], res.loc[g, "계수_분per만건"])

    def test_result_independent_of_input_row_order(self):
        df = self.synthetic_panel({"A": 0.2, "B": 0.0})
        shuffled = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
        a = gu.run_all(df).sort_values("gu").reset_index(drop=True)
        b = gu.run_all(shuffled).sort_values("gu").reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)

    def test_multiple_testing_adjustment(self):
        betas = {f"g{i:02d}": (0.4 if i == 0 else 0.0) for i in range(8)}
        res = gu.run_all(self.synthetic_panel(betas, seed=2))
        self.assertTrue((res["p_holm"] >= res["p값"] - 1e-12).all())    # 보정 p 는 원 p 보다 작아질 수 없다
        self.assertTrue((res["p_BH"] >= res["p값"] - 1e-12).all())
        self.assertTrue((res["p_holm"] >= res["p_BH"] - 1e-12).all())   # Holm 이 BH 보다 보수적
        self.assertTrue(((res["p_holm"] <= 1) & (res["p_BH"] <= 1)).all())
        top = res.iloc[0]                                               # 진짜 효과가 있는 구는 보정 후에도 유의
        self.assertEqual(top["gu"], "g00")
        self.assertLess(top["p_holm"], 0.05)

    def test_null_panel_has_no_adjusted_significance(self):
        betas = {f"g{i:02d}": 0.0 for i in range(10)}
        res = gu.run_all(self.synthetic_panel(betas, seed=4))
        self.assertEqual(int((res["p_holm"] < 0.05).sum()), 0)


if __name__ == "__main__":
    unittest.main()
