# 구별·시간대별 교통 예측 자료

## 01\~24시 확장 버전

기존 파일을 보존하고 `_24h` 접미사로 별도 저장한다.

```powershell
py scripts/09_build_prediction_data.py --year 2023 --full-day
py scripts/09_build_prediction_data.py --year 2022 --full-day
py scripts/10_train_prediction.py --mode interaction --full-day
py scripts/12_test_prediction_24h.py
```

각 연도 집계는 219,000행이다. 물량을 사용하지 않는 달력·상호작용 모델은
2023년 전체 219,000행으로 학습한다. 2022년은 유효한 cost가 없는 600행을
모든 모델에서 동일하게 제외하여 218,400행을 평가한다. 제외 목록은
`prediction_test_excluded_2022_24h.csv`에 저장한다.

`prediction_test_metrics_2022_24h.csv`의 segment:

- `all_24h`: 전체 시간대의 유효 교통 자료
- `work_09_18`: 업무시간대(명절 포함) 91,250행
- `work_legacy_common`: 기존 테스트와 같은 91,000행

`prediction_work_model_comparison_2022_24h.csv`는 이전 업무시간 모델과
24시간 모델을 정확히 동일 관측치에서 비교한다. 전체 시간대는 새벽과 낮의
큰 차이를 포함하므로 전체 R2 상승을 업무시간 성능 개선으로 해석하지 않는다.
`h`는 원자료 컬럼 라벨이다. 시뮬레이션의 실제 시각 및 자정 처리에 연결하는
작업은 아직 수행하지 않았다.

## 2022년 공통 표본 테스트

`py scripts/11_test_prediction.py`는 저장된 2023년 모델을 재학습하지 않고
동일한 2022년 91,000행(물량 불확실일 9/10 제외)에 적용한다.
기존 평균·달력·물량 모델과 전체 학습 날짜의 달력·상호작용 모델을 모두 평가한다.
상호작용 자체의 효과는 같은 학습 표본인 `calendar_full`과 비교한다.

- `prediction_test_metrics_2022.csv`: overall/district/hour/district_hour별 MAE/MSE/RMSE/R2
- `prediction_test_predictions_2022.csv`: 실제값 및 모델별 예측값
- `prediction_test_comparison_2022.csv`: calendar_full 대비 지표 차이
- `prediction_test_metadata_2022.json`: 평가 표본과 모델 해시, 해석 주의점

MAE/RMSE는 분, MSE는 분²다. 전체 R2에는 구별 평균 차이도 포함된다.
테스트를 보고 모델을 변경하면 같은 평가 자료에 대한 반복 모델 선택의 영향을
받을 수 있으므로 이후 결과를 최초 테스트와 구분한다.

## 물량 없는 시간대×요일 모델

`py scripts/10_train_prediction.py --mode interaction`으로 학습한다.
기본 실행은 기존 모델과 상호작용 모델 모두 학습하며,
`--mode original`은 기존 모델만 학습한다.
입력에서 물량 컬럼과 물량 기반
제외 표시를 사용하지 않으며, 유효한 교통 관측 91,250행(1/22 포함)을 사용한다.
가산 달력 모델도 같은 행으로 재학습하여 공정하게 비교한다.

- `prediction_interaction_models_2023/`: 비교용 달력 및 상호작용 모델과 manifest
- `prediction_interaction_train_metrics_2023.csv`: 구별·전체 학습 성능
- `prediction_interaction_coefficients_2023.csv`: 회귀계수
- `prediction_interaction_fitted_2023.csv`: 실제값과 학습 예측값

기존 10번 모델과 출력은 보존한다. 이 단계에서 2022년은 사용하지 않는다.

- `prediction_gu_hour_2023.csv`: 2023년 학습 후보 자료
- `prediction_gu_hour_2022.csv`: 2022년 별도 연도 평가 후보 자료
- 각 연도 `_metadata.json`: 행 수, 결측, 품질 표시 및 집계 검증 결과

한 행은 날짜(`일자`) × 자치구(`gu`) × 시간대 라벨(`h`)이다.
전체 일자를 포함하며, 도시고속도로는 제외한다. `h`는 원자료의 09\~18시
컬럼 라벨로 실제 시간 구간 대응은 공식 확인 전이다.

| 컬럼 | 의미 |
|---|---|
| cost | 거리 가중 소요시간, 분/10km. `600 * t / w` |
| vol | 해당 구의 하루 도착 물량(건). 시간대별 물량이 아니다 |
| vol1 | vol / 10,000 |
| dow | 월요일=0, 일요일=6 |
| month | 월(1\~12) |
| hol | 해당 연도 공휴일·대체공휴일·선거일 표시 |
| pre_hol / post_hol | 공휴일을 포함한 연속 비영업일 묶음 직전/직후 영업일 |
| t / w | 유효 도로의 거리/속도 합 및 거리 합 |
| volume_missing | 구별 일 물량 행 누락 또는 물량 결측 |
| volume_suspect | 물량 기록이 불확실한 명절 당일 또는 물량 0 기록 |
| train_eligible | 물량 및 cost가 사용 가능한 행. 2022년 평가에도 같은 필터 사용 |

물량은 OA-21865(전국 시도 → 서울 자치구)만 합산한다. OA-21867을 더하면
서울발 물량이 중복되므로 사용하지 않는다. 물량 누락은 0으로 대체하지 않는다.
2022-09-10과 2023-01-22는 기록 불확실성으로 날짜 전체를 제외 표시하지만,
행 자체는 삭제하지 않아 전체 자료와 제외 민감도를 확인할 수 있다.

재생성:

```powershell
py scripts/09_build_prediction_data.py --year 2022
py scripts/09_build_prediction_data.py --year 2023
```

선행 입력은 해당 연도 12개월 속도 parquet이며, 2022년 물량은 원본 CSV에서
재집계한다. 2023년 물량은 기존 `vol_gu_daily.csv`를 사용한다.
2022년 공휴일 출처: https://www.kasi.re.kr/kor/publication/post/newsMaterial/28806

2023년 학습 실행: `py scripts/10_train_prediction.py`

- `prediction_models_2023/`: 구별 calendar/calendar_volume 모델 50개,
  시간대 평균 기준표 25개 및 manifest.json. pickle은 신뢰하는 파일만 로드한다.
- `prediction_train_metrics_2023.csv`: 구별·전체 학습 MAE/MSE/RMSE/R2
- `prediction_coefficients_2023.csv`: 구별 회귀계수
- `prediction_train_fitted_2023.csv`: 학습 실제값 및 세 모델의 적합값

학습 지표는 별도 자료의 예측 성능이 아니다. 전체 R2에는 구간 평균 차이도
포함되므로 구별 지표를 함께 확인한다. 2022년 테스트는 아직 실행하지 않았다.
2023년 학습 → 2022년 평가는 이후 연도 예측을
재현하는 평가가 아니라, 다른 연도에 대한 적용 성능 확인으로 해석한다.
