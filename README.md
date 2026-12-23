# 서울 배송 시간대 전략

[![tests](https://github.com/shin-junsoo/seoul-delivery-time-strategy/actions/workflows/tests.yml/badge.svg)](https://github.com/shin-junsoo/seoul-delivery-time-strategy/actions/workflows/tests.yml)

**▶ 앱 바로 보기: https://seoul-delivery-time-strategy.streamlit.app**

![한눈에 보기 화면: 핵심 지표, 시간대별 이동시간, 구별 시간대 격차](docs/images/overview.png)

서울시 도로 통행속도(링크 5천여 개, 2023년 12개월)와 생활물류 택배 물량으로 **어느 구가, 몇 시에 느린가**를 분석하고,
배송 출발 시각과 방문 순서가 하루 주행시간에 미치는 영향을 시뮬레이션한 Streamlit 대시보드입니다.

## 핵심 결과

| 결과 | 근거 |
|---|---|
| 평일 10km 이동시간은 새벽 **21.0분 → 저녁 34.6분(+65%)**. 업무시간 안에서는 18시대가 25개 구 중 23개에서 가장 느림 | 실측, 12개월과 2024-10에서 재현 |
| 시간대 영향은 구마다 다름. 업무시간 내 격차 **강남 39%** vs **강북 9%** | 실측, 월별 순위 상관 평균 0.92 |
| **택배 물량이 많은 날 더 막힌다는 근거는 확인되지 않음** (요일·월·공휴일 통제 회귀, 10만 건당 +0.07분, 95% CI가 0 포함) | 실측, 가설 기각 |
| **순서는 거리 기준이면 충분하고, 추가 개선은 출발 시각에서**. 구를 아무 순서로 돌면 최적보다 약 10% 더 걸리지만 거리가 짧게 이어지는 순서면 차이가 거의 없음(교통 반영 순서 최적화의 추가 효과 1% 미만). 그 위에서 6시 출발은 9시 대비 주행시간 평균 −7.8% | 시뮬레이션(가정 기반), 현실적인 33개 조합 모두에서 단축(전체 48개 중 5개에서는 오히려 증가) |
| 먼저 대응할 구: 강남·서초·구로·강서·성북·성동 (시간대 격차와 물량 모두 큼) | 실측, 중앙값 기준 |

![출발 시각 시뮬레이션 요약: 순서를 거리 기준으로 정하기, 교통 반영 순서 최적화, 6시 출발의 효과 비교 (가정 기반 시나리오)](docs/images/simulation.png)

### 방문 순서와 출발 시각, 무엇이 더 중요한가 (가정 기반 시뮬레이션)

기준 시나리오(인접 4개 구 375개 묶음, 하루 80건, 건당 정차 3분)의 하루 주행시간입니다. 단축률은 묶음별 단축률의 평균입니다.

| 운영 방식 | 하루 주행시간 | 단축률 |
|---|---|---|
| 아무 순서 + 9시 출발 | 328분 | 기준 |
| 아무 순서 + 6시 출발 | 306분 | 6.7% |
| 거리 기준 순서 + 9시 출발 | 301분 | 7.9% |
| **거리 기준 순서 + 6시 출발** | **280분** | **14.5%** |

어느 쪽이 더 큰지는 순회하는 구 수에 따라 달랐습니다(현실적인 33개 조합, 모두 "아무 순서 + 9시 출발" 대비).

| 구 수 | 순서만 정하기 | 6시 출발만 | 순서 효과가 더 큰 조합 |
|---|---|---|---|
| 2개 | 0.3% | **8.3%** | 13개 중 0개 |
| 3개 | 4.1% | **7.0%** | 10개 중 0개 |
| 4개 | **8.1%** | 6.6% | 10개 중 8개 |

- **아무 순서** = 가능한 모든 방문 순서의 평균, **거리 기준 순서** = 구 간 도로 거리 합이 가장 짧은 순서, **현실적인 조합** = 9시 출발 기준 근무 10시간 이하.
- 위의 −7.8%는 거리 기준 순서에서 잰 값(범위 5.5\~15.9%)입니다. 교통까지 반영한 최적 순서에서 재면 −8.1%이며, 대시보드와 REPORT.md는 이 기준을 씁니다.
- 6시가 최적이라는 뜻은 아닙니다. 기준 시나리오에서는 4\~5시 출발이 더 짧았습니다. 5개 구 이상은 계산하지 않았고, 실제 배송 기록으로 검증하지 않았습니다.
- 계산: `scripts/13_order_start_effect.py` → `data/processed/order_start_base.csv`, `order_start_grid.csv`

**사용 기술**: Python · pandas · statsmodels(OLS, HAC 신뢰구간, 다중검정 보정) · Plotly · Streamlit · OSRM · 단위 테스트 69개

## 문서

- 분석 과정과 수집 방법 전체: **[REPORT.md](REPORT.md)**
- 날짜별 예측 시뮬레이션 설명: **[SIMULATION_PREDICTION.md](SIMULATION_PREDICTION.md)**
- 예측 자료·모델 설명: [data/processed/prediction_data_README.md](data/processed/prediction_data_README.md)
- 같은 주제의 기존 프로젝트(2024-10 속도 데이터 기반 Streamlit 앱)를 재설계한 버전입니다.

## 폴더 구조

```
delivery_insight_v2/
├─ app.py                 Streamlit 대시보드 (한눈에 보기 + 7개 메뉴)
├─ docs/images/           README 스크린샷
├─ views/
│   └─ 한눈에_보기.py     핵심 결과 요약 화면 (실측 + 시뮬레이션 요약). app.py의 '한눈에 보기' 메뉴가 실행
├─ sim_core.py            배송 순회 시뮬레이터 (앱과 scripts/06 공용)
├─ prediction_traffic.py  날짜 -> 달력 특성 -> 25개 구 x 24시간 예측 교통표 -> 시뮬레이터 연결
├─ REPORT.md              수집 방법 + 분석 과정 보고서
├─ SIMULATION_PREDICTION.md  날짜별 교통 예측 시뮬레이션 설명
├─ requirements.txt
├─ scripts/               재현용 파이프라인 (번호 순서대로 실행)
│   ├─ common.py          경로, 공휴일, 업무시간 정의, 달력 생성
│   ├─ 01_download.py     원천 데이터 다운로드 (있으면 건너뜀)
│   ├─ 02_to_parquet.py   속도 xlsx -> parquet, 컬럼명 통일
│   ├─ 03_aggregate_speed.py  링크 단위 -> 구/도로유형/요일 집계
│   ├─ 04_build_tables.py     비용표, 격차, 물량 결합, 우선 대응 매트릭스, 통계
│   ├─ 05_geo_distance.py     면적/인접/도로거리(OSRM)
│   ├─ 06_simulation.py       가정 격자, 기간별 재현성, 클러스터별 결과
│   ├─ 07_regression.py       물량↔소요시간 회귀(요일·월·휴일·연휴 전후 통제, HAC 신뢰구간)
│   ├─ 08_regression_gu.py    구별 M3 회귀(25개 구, Holm·BH 보정, 1/22 처리 민감도 S1~S3)
│   ├─ 09_build_prediction_data.py  날짜·구·시간대별 예측 자료 생성 (2022/2023, --full-day 로 01~24시)
│   ├─ 10_train_prediction.py       2023년 구별 cost 예측 모델 학습 (시간 평균·달력·달력+물량·달력 상호작용)
│   ├─ 11_test_prediction.py        업무시간 모델을 2022년 공통 표본으로 평가 (재학습 없음)
│   ├─ 12_test_prediction_24h.py    01~24시 모델을 2022년으로 평가, 업무시간 모델과 동일 표본 비교
│   ├─ 13_order_start_effect.py     방문 순서와 출발 시각 효과 분리 비교 (구 수별)
│   └─ regress_lib.py         회귀 도우미(OLS + HAC)
├─ tests/                 단위 테스트 5개 파일, 69개
└─ data/
    ├─ raw/               원천 데이터 (속도 parquet 2022-01~2023-12 + 2024-10, 생활물류 csv 2022~2023, 경계 GeoJSON, CJ 샘플)
    └─ processed/         분석 결과 표와 예측 모델 (앱이 읽는 파일)
        ├─ prediction_models_2023/                업무시간 모델 (statsmodels pickle)
        └─ prediction_interaction_models_2023_24h/ 24시간 상호작용 모델 (앱의 날짜별 예측이 사용)
```

## 실행

```bash
pip install -r requirements.txt

# 앱만 보려면 (data/processed 가 이미 있음)
streamlit run app.py
# Windows에서 'streamlit' 명령을 찾지 못하면 (Python Scripts 폴더가 PATH에 없을 때)
py -m streamlit run app.py

# 처음부터 재생성하려면 (Windows에서 python 대신 py 사용 가능)
python scripts/01_download.py              # 2023년 속도(12개월)+생활물류+경계. 이미 있으면 건너뜀
python scripts/01_download.py --years 2022 # 2022년 (예측 모델 평가용)
python scripts/01_download.py --years 2024 --speed-months 10-10   # 2024-10 속도 (생활물류는 2023년까지만 제공)
python scripts/02_to_parquet.py            # xlsx -> parquet (파일당 약 1분)
python scripts/03_aggregate_speed.py
python scripts/04_build_tables.py          # 03 이후
python scripts/05_geo_distance.py          # OSRM 공개 서버 호출(구 중심점 좌표만 전송). road_km.csv 가 있으면 호출 생략
python scripts/06_simulation.py            # 04, 05 이후 (약 1~2분)
python scripts/13_order_start_effect.py    # 06 이후 (약 10초). 순서·출발 시각 효과 분리
python scripts/07_regression.py            # 04 이후. 달력 통제 회귀(물량↔소요시간), statsmodels 필요
python scripts/08_regression_gu.py         # 03, 04 이후. 구별 M3 회귀 (결과: regression_gu_*.csv/json)

# 교통 예측 모델 (업무시간 버전)
python scripts/09_build_prediction_data.py --year 2023
python scripts/09_build_prediction_data.py --year 2022
python scripts/10_train_prediction.py      # 2023년만 학습. 2022년 자료는 읽지 않음
python scripts/11_test_prediction.py       # 2022년으로 평가

# 교통 예측 모델 (01~24시 버전, 앱의 날짜별 예측이 사용)
python scripts/09_build_prediction_data.py --year 2023 --full-day
python scripts/09_build_prediction_data.py --year 2022 --full-day
python scripts/10_train_prediction.py --mode interaction --full-day
python scripts/12_test_prediction_24h.py   # 11 결과(업무시간 모델 예측)와 비교하므로 11 이후 실행
```

> 실행 순서: 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12 (07, 08은 04까지만 필요, 13은 06 이후 아무 때나)

> **git 저장소에 없는 파일** (`.gitignore`, 용량 문제): `data/raw/`(원천 데이터 약 710MB, 단 앱 지도용 `data/raw/geo/`는 포함), 예측 모델 pickle(약 1.6GB), 큰 예측 csv 9개.
> 저장소를 새로 받아도 **앱의 모든 메뉴(날짜별 예측 모드 포함)가 바로 실행됩니다.** 앱의 예측은 pickle이 아니라 학습 때 함께 저장된 계수 파일
> `data/processed/prediction_interaction_coefficients_2023_24h.csv`(저장소에 포함)로 계산하며, 결과는 pickle의 예측과 같습니다(테스트로 대조).
> pickle과 원천 데이터는 모델을 다시 학습·평가(scripts 01~12)하거나 일부 테스트(원본 대조)를 돌릴 때만 필요합니다.

## 대시보드 메뉴

| 메뉴 | 내용 |
|---|---|
| 한눈에 보기 | 실측 데이터 핵심 결과(01\~05) + 시뮬레이션 결과 요약(06, 가정 기반 시나리오로 구분 표시, 시뮬레이터 이동 버튼, 결론 5개) |
| 1. 시간대·구별 지체 | 시간대별, 구별 10km 소요시간과 지도 |
| 2. 12개월 재현성 | 월별, 2024-10 재현 여부 |
| 3. 도로유형·평일/주말 | 도로 기능 유형별, 요일 유형별 곡선 |
| 4. 택배 물량 vs 속도 | 달력 통제 회귀, 구별 회귀, 1/22 처리 민감도 |
| 5. 우선 대응 구 | 시간 격차 x 물량 매트릭스 |
| 6. 배송 순회 시뮬레이터 | 구·건수·정차시간·시작시각 설정. **교통 정보: 과거 평균 / 날짜별 모델 예측**, 다른 날짜와 배송시간 비교. 하단에 **가정 민감도**(N·s·K 48개 조합에서 결론 방향 유지 여부, 상세 히트맵은 펼치기) |
| 7. 데이터·방법·한계 | 출처, 방법, 한계 |

## 교통 예측 모델 요약

- 목표 변수: 구별·시간대별 10km 소요시간(cost, 분/10km)
- 입력: 요일, 월, 공휴일, 연휴 직전·직후 (달력 상호작용 모델은 시간대와의 상호작용 포함). 앱이 쓰는 24시간 모델에는 물량이 들어가지 않음
- 학습 2023년, 평가 2022년 (재학습 없음). 2022년 평가 R²:

| 구간 | 시간 평균 | 달력 | 달력 상호작용 |
|---|---|---|---|
| 01\~24시 전체 (218,400행) | 0.77 | 0.84 | **0.90** |
| 업무시간 공통 표본 (91,000행) | 0.35 | 0.59 | **0.73** |

- 전체 R²에는 새벽과 낮의 큰 차이가 반영되므로, 업무시간 성능은 아래 행으로 판단합니다.
- 2023년 이후 날짜는 2023년 패턴을 미래 달력에 적용한 시나리오입니다. 날씨·사고·도로 변화는 반영하지 않으며 실측 개선 효과가 아닙니다.

## 테스트

```bash
python -m unittest discover -s tests -v     # 69개, 약 7초 (data/raw 와 data/processed 필요)
```

- `tests/test_sim_core.py` (21개): 시뮬레이터 검증(속도 균일 시 효과 0, 손계산 일치, 시간 의존 비용 반영, 구현 불변식)
- `tests/test_pipeline.py` (15개): 집계 결과를 원본에서 직접 다시 계산한 값과 대조(생활물류 중복 합산 감지 포함)
- `tests/test_regression.py` (15개): 휴일·연휴 직전·직후 달력 정의, 회귀 함수가 진짜 계수를 복원하는지
- `tests/test_regression_gu.py` (14개): 구별 회귀(08). 자료 결합과 누락 8건, 1월 22일 시나리오(S1\~S3) 관측 수, 입력 순서 무관성, Holm·BH 보정 성질, 구별 계수 복원
- `tests/test_prediction_connection.py` (4개): 날짜별 예측과 시뮬레이터 연결, 미래 달력, 자정 경계 처리

GitHub Actions(`.github/workflows/tests.yml`)가 `main`에 푸시할 때마다 `test_pipeline.py`를 뺀 4개 파일(54개, 이 중 2개는 큰 모델·예측 파일이 없어 건너뜀)을 자동 실행합니다.
원본 데이터와 대조하는 `test_pipeline.py`(15개)는 원천 데이터가 저장소에 없어 로컬에서만 실행합니다.

테스트는 **구현이 의도한 모델대로 동작하는지**를 검증합니다. 모델이 현실과 맞는지(외부 타당성)는 검증하지 않았습니다(REPORT.md 5.9절, 7절).

## 데이터 출처

| 데이터 | 출처 |
|---|---|
| 도로별 일자별 통행속도 | [서울시 TOPIS 자료실](https://topis.seoul.go.kr/refRoom/openRefRoom_1.do) |
| 서울 생활물류(일별 택배 물량) | [서울 열린데이터광장](https://data.seoul.go.kr/dataVisual/seoul/SeoulConsumerLogistics.do) OA-21865(분석에 사용), OA-21867(검증용). **OA-21865의 송하인에 서울이 이미 포함돼 있어 두 파일을 더하면 서울발이 중복됨** |
| 자치구 경계 | [southkorea/seoul-maps](https://github.com/southkorea/seoul-maps) (통계청 2013) |
| 구 간 도로 거리 | [OSRM 공개 서버](https://router.project-osrm.org) |
| 한국 공휴일 (2024년 이후 예측) | [holidays](https://pypi.org/project/holidays/) 패키지. 2022/2023년은 학습 달력과 같은 고정 목록 사용 |

## 주의

- **속도 원본 xlsx 보관 범위**
  - 속도 원본은 월 약 35MB의 xlsx이고, 읽는 데 파일당 약 1분이 걸려서 모든 분석은 변환본인 `data/raw/speed_parquet/`(2022-01\~2023-12, 2024-10, 총 25개월)을 읽습니다. parquet에는 xlsx와 같은 내용이 들어 있고 컬럼명(`~01시` → `01시`)만 통일했습니다.
  - `data/raw/speed_xlsx/`에는 2022년 12개월과 2024-10만 있습니다. 2023년 xlsx 12개(합계 약 420MB)는 parquet으로 변환한 뒤 용량 문제로 보관하지 않았습니다.
  - 따라서 **분석과 앱 실행에는 parquet만 있으면 됩니다.** 원본 xlsx가 필요하면 `python scripts/01_download.py`로 다시 받을 수 있습니다(월 약 35MB). 02번이 이미 parquet이 있는 달은 건너뜁니다.
- 2023년 데이터는 `01_download.py`와 같은 로직의 임시 스크립트로 받았습니다. 파일이 이미 있을 때 건너뛰는 동작과 오류 응답을 걸러내는 동작은 확인했지만, **파일이 하나도 없는 상태에서 이 스크립트로 12개월을 새로 받는 전체 실행은 검증하지 않았습니다.**
- 컬럼 `HH시`는 (HH-1)\~HH시 구간입니다(패턴으로 추정한 뒤 작성자가 확인함, 공식 문서 인용은 없음). REPORT.md 5.8절 참고.
- 예측 모델은 statsmodels pickle로 저장됩니다. **신뢰할 수 있는 로컬 파일만 로드하세요.**
- 날짜별 예측 모드에서 자정을 넘기는 방문 순서는 최적화에서 제외합니다. 미래 임시공휴일은 설치된 holidays 패키지가 반영한 범위까지만 들어갑니다(패키지를 갱신하면 앱 재시작).
