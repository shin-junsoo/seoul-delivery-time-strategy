"""날짜별 교통 예측 연결과 당일 경계 검증."""
import unittest

import numpy as np
import pandas as pd

from prediction_traffic import predicted_world, calendar_features


class PredictionConnectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = predicted_world("2027-01-04")

    def test_future_calendar_and_shape(self):
        self.assertTrue(self.world.same_day)
        self.assertEqual(self.world.cm.shape, (25, 24))
        self.assertTrue((self.world.cm > 0).all())
        self.assertEqual(calendar_features("2027-01-01")["hol"], 1)

    def test_prediction_matches_saved_test(self):
        from prediction_traffic import PROC
        path = PROC / "prediction_test_predictions_2022_24h.csv"
        if not path.exists():
            self.skipTest("큰 예측 결과 파일은 저장소에 없음(scripts/12 로 생성)")
        saved = pd.read_csv(path)
        saved = saved[saved["일자"].eq(20220103)].pivot(index="gu", columns="h", values="calendar_interaction")
        w = predicted_world("2022-01-03")
        np.testing.assert_allclose(w.cm, saved.loc[w.names, range(1, 25)].to_numpy())

    def test_coefficients_match_saved_models(self):
        """계수 파일로 계산한 예측이 저장된 모델(pickle)의 predict 결과와 같은지. pickle 이 있을 때만 실행."""
        import statsmodels.api as sm
        from prediction_traffic import PROC, calendar_features, predict_cost
        folder = PROC / "prediction_interaction_models_2023_24h"
        if not any(folder.glob("*_calendar_interaction.pickle")):
            self.skipTest("모델 pickle 은 저장소에 없음(scripts/10 으로 생성)")
        for date in ["2022-01-03", "2023-01-22", "2023-09-28", "2026-02-17", "2030-12-31"]:
            got = predict_cost(date)
            x = pd.DataFrame({"h": range(1, 25), **calendar_features(date)})
            for gu in ["강남구", "중구", "도봉구"]:
                model = sm.load(folder / f"{gu}_calendar_interaction.pickle")
                np.testing.assert_allclose(got.loc[gu].to_numpy(), np.asarray(model.predict(x)), rtol=0, atol=1e-9)

    def test_same_day_rejects_overnight_and_accepts_midnight(self):
        w = self.world
        idx = 0
        self.assertEqual(w.run([idx], 23, {idx: (0, 60)})[1], 24)
        self.assertTrue(np.isinf(w.run([idx], 23, {idx: (0, 61)})[0]))
        with self.assertRaisesRegex(ValueError, "자정"):
            w.evaluate(w.names[:2], 250, 8, 23)
        curve = w.start_curve(w.names[:2], 250, 8, [23])
        self.assertTrue(curve["주행분"].isna().all())


if __name__ == "__main__":
    unittest.main()
