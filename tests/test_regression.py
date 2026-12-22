"""회귀 분석(달력 정의, 모형 적합) 검증 테스트.

실행:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import build_calendar, HOLIDAYS_ALL, HOLIDAYS  # noqa: E402
from regress_lib import fit  # noqa: E402


class CalendarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = pd.DataFrame(build_calendar()).set_index("일자")
        cls.c = c

    def flags(self, d):
        r = self.c.loc[d]
        return int(r.hol), int(r.pre_hol), int(r.post_hol)

    def test_year_covered(self):
        self.assertEqual(len(self.c), 365)

    def test_holiday_count(self):
        self.assertEqual(int(self.c.hol.sum()), 18)       # 2023년 공휴일(주말 걸친 날 포함)

    def test_weekday_holidays_match_speed_pipeline_list(self):
        wk = {d for d in HOLIDAYS_ALL if 20230101 <= d <= 20231231 and pd.Timestamp(str(d)).weekday() < 5}
        self.assertEqual(wk, {d for d in HOLIDAYS if d // 10000 == 2023})

    def test_chuseok_block(self):
        # 9/28(목)~10/3(화)이 한 덩어리 연휴 → 직전 9/27(수), 직후 10/4(수)
        self.assertEqual(self.flags(20230927), (0, 1, 0))
        self.assertEqual(self.flags(20231004), (0, 0, 1))
        for d in (20230928, 20230929, 20231002, 20231003):
            self.assertEqual(self.flags(d)[1:], (0, 0))

    def test_hangul_day_block(self):
        # 10/7(토)~10/9(월): 직전 10/6(금), 직후 10/10(화)
        self.assertEqual(self.flags(20231006), (0, 1, 0))
        self.assertEqual(self.flags(20231010), (0, 0, 1))
        self.assertEqual(self.flags(20231005), (0, 0, 0))       # 두 연휴 사이의 평범한 날

    def test_seollal_block(self):
        self.assertEqual(self.flags(20230120), (0, 1, 0))
        self.assertEqual(self.flags(20230125), (0, 0, 1))

    def test_single_weekday_holiday(self):
        self.assertEqual(self.flags(20230814), (0, 1, 0))       # 광복절(화) 전날(월)
        self.assertEqual(self.flags(20230815), (1, 0, 0))
        self.assertEqual(self.flags(20230816), (0, 0, 1))

    def test_year_boundary(self):
        self.assertEqual(self.flags(20230102), (0, 0, 1))       # 신정(일) 연휴 직후
        self.assertEqual(self.flags(20231229), (0, 1, 0))       # 2024-01-01(월) 연휴 직전
        self.assertEqual(self.flags(20231226), (0, 0, 1))

    def test_ordinary_days_have_no_flags(self):
        for d in (20230612, 20230613, 20230712, 20231115):
            self.assertEqual(self.flags(d), (0, 0, 0))

    def test_weekend_only_blocks_are_not_holiday_blocks(self):
        # 공휴일이 없는 평범한 토·일 묶음은 직전·직후를 만들지 않는다
        self.assertEqual(self.flags(20230714), (0, 0, 0))       # 금
        self.assertEqual(self.flags(20230717), (0, 0, 0))       # 월

    def test_no_flags_depend_on_volume_or_speed(self):
        # 달력 함수는 외부 데이터를 읽지 않는다(같은 입력 → 같은 출력)
        self.assertEqual(build_calendar(), build_calendar())


class RegressionTest(unittest.TestCase):
    def synthetic(self, beta, n=365, seed=0, noise=0.3):
        rng = np.random.default_rng(seed)
        cal = pd.DataFrame(build_calendar())
        d = pd.to_datetime(cal["일자"].astype(str))
        df = cal.assign(dow=d.dt.dayofweek.values, month=d.dt.month.values)
        vol10 = rng.normal(10, 3, n)
        dow_eff = np.array([0, 0.5, 0.6, 0.6, 1.0, -1.0, -3.0])[df.dow]
        y = 25 + beta * vol10 + dow_eff - 3 * df.hol + rng.normal(0, noise, n)
        return df.assign(vol10=vol10, cost=y)

    def test_recovers_true_coefficient(self):
        df = self.synthetic(beta=0.20)
        r = fit(df, "cost ~ vol10 + C(dow) + C(month) + hol + pre_hol + post_hol")
        self.assertAlmostEqual(r["coef"], 0.20, delta=0.03)
        self.assertLess(r["lo"], 0.20)
        self.assertGreater(r["hi"], 0.20)

    def test_zero_effect_ci_covers_zero(self):
        df = self.synthetic(beta=0.0, seed=3)
        r = fit(df, "cost ~ vol10 + C(dow) + C(month) + hol + pre_hol + post_hol")
        self.assertLess(r["lo"], 0.0)
        self.assertGreater(r["hi"], 0.0)

    def test_ci_contains_estimate_and_is_symmetric(self):
        df = self.synthetic(beta=0.1, seed=5)
        r = fit(df, "cost ~ vol10 + C(dow)")
        self.assertLess(r["lo"], r["coef"])
        self.assertGreater(r["hi"], r["coef"])
        self.assertAlmostEqual(r["coef"] - r["lo"], r["hi"] - r["coef"], places=9)

    def test_confounded_by_holiday_without_controls(self):
        """휴일 효과를 통제하지 않으면 물량 계수가 오염되고, 달력 변수를 넣으면 줄어드는지 확인."""
        rng = np.random.default_rng(7)
        cal = pd.DataFrame(build_calendar())
        d = pd.to_datetime(cal["일자"].astype(str))
        df = cal.assign(dow=d.dt.dayofweek.values, month=d.dt.month.values)
        vol10 = np.where(df.hol == 1, 1.0, 12.0) + rng.normal(0, 1, len(df))   # 휴일엔 물량이 적다
        df = df.assign(vol10=vol10, cost=26 + 4 * (1 - df.hol) + rng.normal(0, 0.3, len(df)))   # 진짜 물량 효과는 0
        naive = fit(df, "cost ~ vol10")
        ctrl = fit(df, "cost ~ vol10 + C(dow) + hol + pre_hol + post_hol")
        self.assertGreater(abs(naive["coef"]), 0.15)
        self.assertLess(abs(ctrl["coef"]), 0.10)


if __name__ == "__main__":
    unittest.main()
