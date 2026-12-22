"""2023년 구별 시간대 cost 예측 학습. 2022년 자료는 읽지 않는다.

실행: py scripts/10_train_prediction.py
모델은 statsmodels pickle로 저장한다. 신뢰할 수 있는 로컬 파일만 로드할 것.
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf

from common import PROC


FORMULAS = {
    "calendar": "cost ~ C(h) + C(dow) + C(month) + hol + pre_hol + post_hol",
    "calendar_volume": "cost ~ C(h) + C(dow) + C(month) + hol + pre_hol + post_hol + vol1",
}


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    error = actual - predicted
    mse = float(np.mean(error ** 2))
    total = float(np.sum((actual - actual.mean()) ** 2))
    return dict(n=len(actual), MAE=float(np.mean(np.abs(error))), MSE=mse,
                RMSE=float(np.sqrt(mse)), R2=1 - float(np.sum(error ** 2)) / total if total else None)


def train_original():
    source = PROC / "prediction_gu_hour_2023.csv"
    data = pd.read_csv(source, encoding="utf-8-sig")
    assert data["일자"].between(20230101, 20231231).all()
    assert not data.duplicated(["일자", "gu", "h"]).any()
    assert data.train_eligible.isin([True, False]).all()
    train = data[data.train_eligible.eq(True)].sort_values(["gu", "일자", "h"]).copy()
    required = ["cost", "vol1", "h", "dow", "month", "hol", "pre_hol", "post_hol"]
    assert np.isfinite(train[required].to_numpy(float)).all()
    assert train.cost.gt(0).all() and train.gu.nunique() == 25
    folder = PROC / "prediction_models_2023"
    folder.mkdir(exist_ok=True)
    scores, coefficients, predictions, manifest = [], [], [], []
    for gu, d in train.groupby("gu", sort=True):
        assert set(d.h) == set(range(9, 19))
        baseline = d.groupby("h").cost.mean()
        pd.DataFrame({"h": baseline.index, "cost": baseline.values}).to_csv(
            folder / f"{gu}_hour_mean.csv", index=False, encoding="utf-8-sig")
        pred = d[["일자", "gu", "h", "cost"]].copy()
        pred["hour_mean"] = d.h.map(baseline)
        scores.append(dict(gu=gu, model="hour_mean", split="train", **metrics(d.cost, pred.hour_mean)))
        for name, formula in FORMULAS.items():
            model = smf.ols(formula, data=d, missing="raise").fit()
            assert model.nobs == len(d)
            assert np.linalg.matrix_rank(model.model.exog) == model.model.exog.shape[1]
            estimated = model.predict(d)
            assert np.isfinite(estimated).all()
            path = folder / f"{gu}_{name}.pickle"
            model.save(path)
            # 저장 후 실제 로드·예측 경로도 검증한다.
            loaded = sm.load(path)
            np.testing.assert_allclose(loaded.predict(d.iloc[:10]), estimated.iloc[:10])
            pred[name] = estimated
            scores.append(dict(gu=gu, model=name, split="train", **metrics(d.cost, estimated)))
            coefficients.extend(dict(gu=gu, model=name, term=term, coefficient=float(value))
                                for term, value in model.params.items())
            manifest.append(dict(gu=gu, model=name, file=path.name, formula=formula,
                                 n=int(model.nobs), parameters=len(model.params)))
        predictions.append(pred)
        print(gu, len(d), "학습·저장 검증 완료", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    for name in ["hour_mean", *FORMULAS]:
        scores.append(dict(gu="ALL", model=name, split="train", **metrics(pred.cost, pred[name])))
    pd.DataFrame(scores).to_csv(PROC / "prediction_train_metrics_2023.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coefficients).to_csv(PROC / "prediction_coefficients_2023.csv", index=False, encoding="utf-8-sig")
    pred.to_csv(PROC / "prediction_train_fitted_2023.csv", index=False, encoding="utf-8-sig")
    info = dict(train_year=2023, source=source.name, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                rows_input=len(data), rows_used=len(train), rows_excluded=len(data)-len(train),
                districts=int(train.gu.nunique()), statsmodels_version=statsmodels.__version__,
                baseline="구별·시간대별 2023년 학습 평균", models=manifest,
                notes=["모든 지표는 학습 성능이며 별도 연도 예측 성능이 아니다.",
                       "2022년 데이터는 학습·모델 선택·평가에 사용하지 않았다.",
                       "ALL R2는 전체 행 기준이며 구 사이 평균 차이도 포함한다. 구별 R2를 함께 확인한다.",
                       "물량은 실제 당일 구별 일 물량이다. 시간대별 물량이 아니다.",
                       "OLS 점예측용 모델이며 p값·신뢰구간의 독립 오차 가정을 주장하지 않는다.",
                       "시간대·요일 효과는 가산적이며 상호작용은 포함하지 않는다."])
    (folder / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(scores).query("gu == 'ALL'").to_string(index=False))


INTERACTION_FORMULAS = {
    "calendar": FORMULAS["calendar"],
    "calendar_interaction": "cost ~ C(h) * C(dow) + C(month) + hol + pre_hol + post_hol",
}


def train_interaction(full_day=False):
    suffix = "_24h" if full_day else ""
    source = PROC / f"prediction_gu_hour_2023{suffix}.csv"
    raw = pd.read_csv(source, encoding="utf-8-sig")
    columns = ["일자", "gu", "h", "cost", "dow", "month", "hol", "pre_hol", "post_hol"]
    data = raw[columns].copy()
    assert data["일자"].between(20230101, 20231231).all()
    assert not data.duplicated(["일자", "gu", "h"]).any()
    numeric = [c for c in columns if c != "gu"]
    valid = np.isfinite(data[numeric].to_numpy(float)).all(axis=1) & data.cost.gt(0)
    data = data.loc[valid].sort_values(["gu", "일자", "h"])
    assert data.gu.nunique() == 25
    folder = PROC / f"prediction_interaction_models_2023{suffix}"
    folder.mkdir(exist_ok=True)
    scores, coefs, fitted, models = [], [], [], []
    for gu, d in data.groupby("gu", sort=True):
        assert len(d) == 365 * (24 if full_day else 10)
        p = d[["일자", "gu", "h", "cost"]].copy()
        for name, formula in INTERACTION_FORMULAS.items():
            model = smf.ols(formula, data=d, missing="raise").fit()
            rank = np.linalg.matrix_rank(model.model.exog)
            assert rank == len(model.params)
            pred = model.predict(d)
            assert np.isfinite(pred).all() and model.nobs == len(d)
            path = folder / f"{gu}_{name}.pickle"
            model.save(path)
            loaded = sm.load(path)
            np.testing.assert_allclose(loaded.predict(d.iloc[::100]), pred.iloc[::100])
            scores.append(dict(gu=gu, model=name, split="train", **metrics(d.cost, pred),
                               adjusted_R2=float(model.rsquared_adj), parameters=len(model.params)))
            coefs.extend(dict(gu=gu, model=name, term=k, coefficient=float(v)) for k, v in model.params.items())
            p[name] = pred
            models.append(dict(gu=gu, model=name, formula=formula, file=path.name, n=len(d), parameters=len(model.params)))
        # 중첩 OLS의 잔차제곱합은 상호작용 추가로 증가하지 않아야 한다.
        assert ((p.cost-p.calendar_interaction)**2).sum() <= ((p.cost-p.calendar)**2).sum() + 1e-8
        fitted.append(p)
        print(gu, "완료", flush=True)
    fitted = pd.concat(fitted, ignore_index=True)
    for name in INTERACTION_FORMULAS:
        scores.append(dict(gu="ALL", model=name, split="train", **metrics(fitted.cost, fitted[name])))
    scores = pd.DataFrame(scores)
    scores.to_csv(PROC / f"prediction_interaction_train_metrics_2023{suffix}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coefs).to_csv(PROC / f"prediction_interaction_coefficients_2023{suffix}.csv", index=False, encoding="utf-8-sig")
    fitted.to_csv(PROC / f"prediction_interaction_fitted_2023{suffix}.csv", index=False, encoding="utf-8-sig")
    info = dict(year=2023, source=source.name, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                rows_input=len(raw), rows_used=len(data), rows_excluded=len(raw)-len(data), models=models,
                notes=["물량은 설명변수·행 선택 모두에 사용하지 않는다. 2023-01-22도 포함한다.",
                       "가산 달력 모델도 같은 전체 유효 교통 자료로 재학습해 비교한다.",
                       "기존 10번 결과는 1/22 제외 자료이므로 이 결과와 표본이 다르다.",
                       "모든 성능은 학습 자료 기준이며 2022년은 사용하지 않았다.",
                       "전체 R2에는 구 사이 평균 차이가 포함된다.",
                       "p값이나 독립 오차 가정에 기반한 유의성 판단은 제공하지 않는다."])
    (folder / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(scores.query("gu == 'ALL'").to_string(index=False))
    print(scores.query("gu != 'ALL'").groupby("model").R2.agg(["min", "mean", "max"]).to_string())



def main():
    parser = argparse.ArgumentParser(description="2023년 구별 cost 예측 학습")
    parser.add_argument("--mode", choices=["all", "original", "interaction"], default="all",
                        help="all: 전체, original: 기존 모델, interaction: 물량 없는 상호작용 모델")
    parser.add_argument("--full-day", action="store_true", help="01~24시 상호작용·달력 모델 학습")
    args = parser.parse_args()
    if args.full_day:
        if args.mode == "original":
            parser.error("--full-day는 interaction 또는 all 모드에서 사용하세요.")
        train_interaction(full_day=True)
        return
    mode = args.mode
    if mode in ("all", "original"):
        train_original()
    if mode in ("all", "interaction"):
        train_interaction()


if __name__ == "__main__":
    main()
