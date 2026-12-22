"""파이프라인(집계) 검증 테스트: 원본에서 직접 다시 계산한 값과 결과 표가 일치하는지 확인한다.

실행:  python -m unittest discover -s tests -v   (원본 parquet/csv 가 data/raw 에 있어야 함)
"""
import glob
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import HOLIDAYS, WORK_HOURS  # noqa: E402

RAW = ROOT / "data" / "raw"
P = ROOT / "data" / "processed"


def direct_cost(df, hours):
    """집계 코드를 쓰지 않고 순수 pandas로 직접 계산: 600 * sum(d/v) / sum(d)."""
    t = w = 0.0
    for h in hours:
        v = df[f"{h:02d}시"]
        ok = v.notna()
        t += (df.loc[ok, "거리"] / v[ok]).sum()
        w += df.loc[ok, "거리"].sum()
    return 600 * t / w


class SpeedAggregationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_parquet(RAW / "speed_parquet" / "speed_202310.parquet")
        cls.cost = pd.read_csv(P / "cost_gu_hour.csv", encoding="utf-8-sig")
        cls.wk = cls.raw[(~cls.raw["요일"].isin(["토", "일"])) & (~cls.raw["일자"].isin(HOLIDAYS))
                         & (cls.raw["기능유형구분"] != "도시고속도로")]

    def test_gu_hour_matches_direct_recompute(self):
        for gu, h in [("강남구", 19), ("중구", 9), ("강북구", 4), ("송파구", 13)]:
            d = self.wk[self.wk["권역구분"] == gu]
            got = self.cost[(self.cost["period"] == "2023-10") & (self.cost["gu"] == gu) & (self.cost["h"] == h)]["cost"].iloc[0]
            self.assertAlmostEqual(got, direct_cost(d, [h]), places=6, msg=f"{gu} {h}")

    def test_city_level_matches(self):
        city = pd.read_csv(P / "city_curve.csv", encoding="utf-8-sig")
        got = city[(city["period"] == "2023-10") & (city["h"] == 19)]["cost"].iloc[0]
        self.assertAlmostEqual(got, direct_cost(self.wk, [19]), places=6)

    def test_holidays_excluded(self):
        # 2023-10 평일 제외일: 10/2(임시공휴일), 10/3(개천절), 10/9(한글날)
        self.assertTrue(self.wk["일자"].isin([20231002, 20231003, 20231009]).sum() == 0)
        self.assertFalse(self.wk["요일"].isin(["토", "일"]).any())

    def test_highway_excluded(self):
        self.assertFalse((self.wk["기능유형구분"] == "도시고속도로").any())

    def test_annual_is_combination_of_months(self):
        # 연간 = 12개월 t,w 합산이므로 월별 평균과는 다를 수 있으나 월별 최소~최대 범위 안에 있어야 한다.
        c = self.cost
        a = c[(c["period"] == "2023") & (c["gu"] == "강남구") & (c["h"] == 19)]["cost"].iloc[0]
        m = c[(c["period"].str.match(r"2023-\d\d")) & (c["gu"] == "강남구") & (c["h"] == 19)]["cost"]
        self.assertGreaterEqual(a, m.min() - 1e-9)
        self.assertLessEqual(a, m.max() + 1e-9)

    def test_gap_metric_recompute(self):
        c = self.cost[(self.cost["period"] == "2023") & (self.cost["gu"] == "강남구") & (self.cost["h"].isin(WORK_HOURS))]
        want = (c["cost"].max() / c["cost"].min() - 1) * 100
        got = pd.read_csv(P / "gap_by_gu.csv", encoding="utf-8-sig").set_index("gu").loc["강남구", "2023"]
        self.assertAlmostEqual(got, want, places=6)

    def test_harmonic_vs_arithmetic_difference(self):
        """거리 가중 조화평균과 단순 산술평균이 다르다는 것(그래서 방식 선택이 중요하다는 것)을 확인."""
        d = self.wk[self.wk["권역구분"] == "강남구"]
        arith_speed = d["19시"].mean()
        harm_speed = 10 / (direct_cost(d, [19]) / 60)   # km/h
        self.assertNotAlmostEqual(arith_speed, harm_speed, delta=0.05)


def raw_total(tag):
    tot = 0
    for f in glob.glob(str(RAW / "logistics" / f"{tag}_2023*.csv")):
        x = pd.read_csv(f, encoding="cp949")
        tot += int(x[[c for c in x.columns if c.startswith("대분류")]].to_numpy().sum())
    return tot


class VolumeAggregationTest(unittest.TestCase):
    def test_total_equals_sido_file_only(self):
        """OD_SIDO_SEOULGU(송하인에 서울 포함 17개 시도 -> 서울 구)만으로 총량이 완성된다."""
        vd = pd.read_csv(P / "vol_gu_daily.csv", encoding="utf-8-sig")
        self.assertEqual(int(vd["vol"].sum()), raw_total("OD_SIDO_SEOULGU"))

    def test_no_double_counting_of_seoul_origin(self):
        """과거 오류 재발 방지: 서울발 물량이 OD_SEOULGU 와 OD_SIDO_SEOULGU 양쪽에 있으므로 둘을 더하면 안 된다."""
        vd = pd.read_csv(P / "vol_gu_daily.csv", encoding="utf-8-sig")
        both = raw_total("OD_SIDO_SEOULGU") + raw_total("OD_SEOULGU")
        self.assertLess(int(vd["vol"].sum()), both)
        self.assertAlmostEqual(vd["vol"].sum() / both, 0.833, delta=0.02)   # 중복 합산 대비 약 83%

    def test_two_files_overlap_for_seoul_origin(self):
        """OD_SIDO_SEOULGU 의 서울발 물량 ≈ OD_SEOULGU 총량(둘이 같은 물량임을 데이터로 확인)."""
        seoul_in_sido = 0
        for f in glob.glob(str(RAW / "logistics" / "OD_SIDO_SEOULGU_2023*.csv")):
            x = pd.read_csv(f, encoding="cp949")
            v = [c for c in x.columns if c.startswith("대분류")]
            seoul_in_sido += int(x.loc[x["송하인_시명"] == "서울특별시", v].to_numpy().sum())
        ratio = seoul_in_sido / raw_total("OD_SEOULGU")
        self.assertAlmostEqual(ratio, 1.0, delta=0.02)
        st = pd.read_json(P / "stats.json", typ="series")
        self.assertAlmostEqual(st["vol_seoul_overlap_ratio"], ratio, places=6)

    def test_sido_file_contains_seoul_origin(self):
        x = pd.read_csv(RAW / "logistics" / "OD_SIDO_SEOULGU_202310.csv", encoding="cp949")
        self.assertIn("서울특별시", set(x["송하인_시명"]))
        self.assertEqual(x["송하인_시명"].nunique(), 17)

    def test_share_sums_to_100(self):
        s = pd.read_csv(P / "vol_share.csv", encoding="utf-8-sig")
        self.assertAlmostEqual(float(s["비중%"].sum()), 100.0, places=6)

    def test_daily_covers_year(self):
        vd = pd.read_csv(P / "vol_gu_daily.csv", encoding="utf-8-sig")
        self.assertEqual(vd["일자"].nunique(), 365)
        self.assertEqual(vd["gu"].nunique(), 25)


class JoinStatsTest(unittest.TestCase):
    def test_correlation_recompute(self):
        m = pd.read_csv(P / "daily_city.csv", encoding="utf-8-sig")
        self.assertEqual(len(m), 365)
        self.assertAlmostEqual(m["vol"].corr(m["cost"]), pd.read_json(P / "stats.json", typ="series")["join_corr_all"], places=9)

    def test_dow_control_removes_weekday_confound(self):
        m = pd.read_csv(P / "daily_city.csv", encoding="utf-8-sig")
        wk = m[(m["dow"] < 5) & (m["vol"] > m[m["dow"] < 5]["vol"].quantile(0.1))].copy()
        for k in ("vol", "cost"):
            wk[k] = wk[k] - wk.groupby("dow")[k].transform("mean")
        # 요일 평균을 제거하면 요일별 평균이 0이어야 한다
        self.assertTrue(np.allclose(wk.groupby("dow")["vol"].mean(), 0, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
