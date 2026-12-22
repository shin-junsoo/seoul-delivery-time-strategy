"""저장된 2023년 모델 모두를 동일한 2022년 행으로 평가. 재학습하지 않는다."""
import hashlib
import json
from importlib import import_module

import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import PROC

metrics = import_module("10_train_prediction").metrics
MODELS = {
    "calendar_original": ("prediction_models_2023", "calendar"),
    "calendar_volume": ("prediction_models_2023", "calendar_volume"),
    "calendar_full": ("prediction_interaction_models_2023", "calendar"),
    "calendar_interaction": ("prediction_interaction_models_2023", "calendar_interaction"),
}


def main():
    source = PROC / "prediction_gu_hour_2022.csv"
    raw = pd.read_csv(source, encoding="utf-8-sig")
    assert raw["일자"].between(20220101, 20221231).all()
    assert not raw.duplicated(["일자", "gu", "h"]).any()
    assert raw.train_eligible.isin([True, False]).all()
    required = ["cost", "vol1", "h", "dow", "month", "hol", "pre_hol", "post_hol"]
    valid = raw.train_eligible.eq(True) & np.isfinite(raw[required].to_numpy(float)).all(axis=1) & raw.cost.gt(0)
    data = raw.loc[valid].sort_values(["gu", "일자", "h"]).copy()
    assert len(data) > 0 and data.gu.nunique() == 25
    # 저장된 모델이 현재의 2023년 원자료로 학습됐는지 확인한다.
    train_hash = hashlib.sha256((PROC / "prediction_gu_hour_2023.csv").read_bytes()).hexdigest()
    for folder in {v[0] for v in MODELS.values()}:
        manifest = json.loads((PROC / folder / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["source_sha256"] == train_hash
    outputs, artifacts = [], []
    for gu, d in data.groupby("gu", sort=True):
        p = d[["일자", "gu", "h", "cost", "vol1"]].copy()
        baseline_path = PROC / "prediction_models_2023" / f"{gu}_hour_mean.csv"
        baseline = pd.read_csv(baseline_path).set_index("h").cost
        p["hour_mean"] = d.h.map(baseline)
        for name, (folder, suffix) in MODELS.items():
            path = PROC / folder / f"{gu}_{suffix}.pickle"
            model = sm.load(path)
            assert model.model.data.frame["일자"].between(20230101, 20231231).all()
            p[name] = np.asarray(model.predict(d))
            artifacts.append(dict(gu=gu, model=name, file=str(path.relative_to(PROC)),
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(), train_n=int(model.nobs)))
        assert np.isfinite(p[["hour_mean", *MODELS]].to_numpy()).all()
        outputs.append(p)
        print(gu, len(d), "평가 완료", flush=True)
    pred = pd.concat(outputs, ignore_index=True).sort_values(["일자", "gu", "h"])
    model_names = ["hour_mean", *MODELS]
    rows = []
    for name in model_names:
        for scope, keys in [("overall", None), ("district", "gu"), ("hour", "h"), ("district_hour", ["gu", "h"])]:
            groups = [(None, pred)] if keys is None else pred.groupby(keys, sort=True)
            for key, d in groups:
                row = dict(scope=scope, gu="ALL", h="ALL", model=name, split="test_2022", **metrics(d.cost, d[name]))
                if scope == "district":
                    row["gu"] = key
                elif scope == "hour":
                    row["h"] = key
                elif scope == "district_hour":
                    row["gu"], row["h"] = key
                rows.append(row)
    result = pd.DataFrame(rows)
    assert result.groupby(["scope", "gu", "h"]).n.nunique().eq(1).all()
    pred.to_csv(PROC / "prediction_test_predictions_2022.csv", index=False, encoding="utf-8-sig")
    result.to_csv(PROC / "prediction_test_metrics_2022.csv", index=False, encoding="utf-8-sig")
    reference = result[result.model.eq("calendar_full")][["scope", "gu", "h", "MAE", "RMSE", "R2"]]
    comparison = result.merge(reference, on=["scope", "gu", "h"], suffixes=("", "_calendar_full"), validate="m:1")
    for metric in ["MAE", "RMSE", "R2"]:
        comparison[f"delta_{metric}"] = comparison[metric] - comparison[f"{metric}_calendar_full"]
    comparison.to_csv(PROC / "prediction_test_comparison_2022.csv", index=False, encoding="utf-8-sig")
    info = dict(train_year=2023, test_year=2022, input_rows=len(raw), common_test_rows=len(pred),
                excluded_rows=int((~valid).sum()), dates=int(pred["일자"].nunique()), districts=int(pred.gu.nunique()),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), artifacts=artifacts)
    info["notes"] = ["모든 모델에 동일한 관측치 적용. 물량 불확실일 2022-09-10 제외.",
        "저장된 모델의 계수를 고정해 사용하며 재학습하지 않는다.",
        "calendar_original/volume 및 hour_mean은 2023년 91,000행 기반. calendar_full/interaction은 91,250행 기반.",
        "상호작용 효과는 동일 학습 표본인 calendar_full과 비교한다.",
        "전체 R2는 구 사이 평균 차이도 포함한다. 구별 지표와 함께 해석한다.",
        "물량 모델은 실제 당일 물량을 안다는 조건의 평가다.",
        "이후 연도 예측 검증이 아니라 과거의 다른 연도에 대한 적용 평가다.",
        "비교표 delta는 해당 모델에서 calendar_full을 뺀 값이다. MAE/RMSE 음수 및 R2 양수가 개선이다."]
    (PROC / "prediction_test_metadata_2022.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result.query("scope == 'overall'").to_string(index=False))
    print(result.query("scope == 'district'").groupby("model").R2.agg(["min", "mean", "max"]).to_string())


if __name__ == "__main__":
    main()
