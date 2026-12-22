"""01~24시 달력·상호작용 모델의 2022년 평가. 물량에 의한 날짜 제외 없음."""
import hashlib
import json
from importlib import import_module

import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import PROC

metrics = import_module("10_train_prediction").metrics
NAMES = ["hour_mean", "calendar", "calendar_interaction"]


def main():
    folder = PROC / "prediction_interaction_models_2023_24h"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    train_path = PROC / "prediction_gu_hour_2023_24h.csv"
    test_path = PROC / "prediction_gu_hour_2022_24h.csv"
    assert manifest["source_sha256"] == hashlib.sha256(train_path.read_bytes()).hexdigest()
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    assert test["일자"].between(20220101, 20221231).all()
    assert train["일자"].between(20230101, 20231231).all()
    cols = ["cost", "h", "dow", "month", "hol", "pre_hol", "post_hol"]
    for df in [train, test]:
        assert len(df) == 365 * 25 * 24
        assert not df.duplicated(["일자", "gu", "h"]).any()
    assert np.isfinite(train[cols].to_numpy(float)).all() and train.cost.gt(0).all()
    test_rows_input = len(test)
    valid = np.isfinite(test[cols].to_numpy(float)).all(axis=1) & test.cost.gt(0)
    excluded = test.loc[~valid, ["일자", "gu", "h", "cost", "w"]]
    excluded.to_csv(PROC / "prediction_test_excluded_2022_24h.csv", index=False, encoding="utf-8-sig")
    test = test.loc[valid].copy()
    outputs = []
    for gu, d in test.groupby("gu", sort=True):
        p = d[["일자", "gu", "h", "cost"]].copy()
        baseline = train[train.gu.eq(gu)].groupby("h").cost.mean()
        p["hour_mean"] = d.h.map(baseline)
        for name in NAMES[1:]:
            model = sm.load(folder / f"{gu}_{name}.pickle")
            assert model.nobs == 8760
            p[name] = np.asarray(model.predict(d))
        assert np.isfinite(p[NAMES].to_numpy()).all()
        outputs.append(p)
    pred = pd.concat(outputs, ignore_index=True).sort_values(["일자", "gu", "h"])
    rows = []
    segments = {
        "all_24h": pred,
        "work_09_18": pred[pred.h.between(9, 18)],
        "work_legacy_common": pred[pred.h.between(9, 18) & pred["일자"].ne(20220910)],
    }
    for segment, sample in segments.items():
        for scope, keys in [("overall", None), ("district", "gu"), ("hour", "h")]:
            groups = [("ALL", sample)] if keys is None else sample.groupby(keys)
            for key, d in groups:
                for name in NAMES:
                    rows.append(dict(segment=segment, scope=scope, gu=key if scope == "district" else "ALL",
                                     h=key if scope == "hour" else "ALL", model=name,
                                     **metrics(d.cost, d[name])))
    result = pd.DataFrame(rows)
    assert result.groupby(["segment", "scope", "gu", "h"]).n.nunique().eq(1).all()
    result.to_csv(PROC / "prediction_test_metrics_2022_24h.csv", index=False, encoding="utf-8-sig")
    pred.to_csv(PROC / "prediction_test_predictions_2022_24h.csv", index=False, encoding="utf-8-sig")
    # 기존 09~18시 모델과 정확히 같은 날짜·구·시간대에서 비교한다.
    legacy = pd.read_csv(PROC / "prediction_test_predictions_2022.csv")
    matched = legacy.merge(pred, on=["일자", "gu", "h"], suffixes=("_09_18_model", "_24h_model"), validate="1:1")
    assert len(matched) == len(legacy) == 91000
    np.testing.assert_allclose(matched.cost_09_18_model, matched.cost_24h_model)
    comparison = []
    for name in ["calendar", "calendar_interaction"]:
        old_column = "calendar_full" if name == "calendar" else name
        for scope, key, d in [("overall", "ALL", matched)] + [("district", g, d) for g, d in matched.groupby("gu")]:
            for version, col in [("09_18_model", old_column + "_09_18_model" if old_column == "calendar_interaction" else old_column),
                                 ("24h_model", name + "_24h_model" if name == "calendar_interaction" else name)]:
                comparison.append(dict(scope=scope, gu=key, model=name, version=version,
                                       **metrics(d.cost_24h_model, d[col])))
    pd.DataFrame(comparison).to_csv(PROC / "prediction_work_model_comparison_2022_24h.csv", index=False, encoding="utf-8-sig")
    info = dict(train_year=2023, test_year=2022, train_rows=len(train), test_input_rows=test_rows_input,
                test_rows=len(test), excluded_invalid_cost_rows=len(excluded), hours=list(range(1,25)),
                test_source_sha256=hashlib.sha256(test_path.read_bytes()).hexdigest(),
                notes=["물량은 입력과 행 선택 모두에 사용하지 않아 명절 날짜도 포함한다.",
                       "시간은 원자료의 컬럼 라벨이며 실제 시간 구간 대응은 미확인이다.",
                       "모든 지표는 재학습 없는 다른 연도 적용 평가다. 이미 확인한 2022년의 반복 평가다.",
                       "all_24h와 work_09_18의 전체 R2는 대상 분산이 달라 직접적인 우열 비교를 피한다.",
                       "work_legacy_common은 이전 테스트와 같은 91,000행이다.",
                       "평균 기준은 2023년 365일의 구별·시간대별 평균이다."])
    (PROC / "prediction_test_metadata_2022_24h.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result.query("scope == 'overall'").to_string(index=False))
    print(pd.DataFrame(comparison).query("scope == 'overall'").to_string(index=False))


if __name__ == "__main__":
    main()
