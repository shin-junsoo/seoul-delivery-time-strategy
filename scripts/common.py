"""공통 경로와 상수."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# 분석 기간: 2023년 12개월(주 분석) + 2024-10(초기 분석, 재현성 비교용)
PERIODS_2023 = [f"2023-{m:02d}" for m in range(1, 13)]
PERIODS = PERIODS_2023 + ["2024-10"]

# 평일 분석에서 제외하는 날(공휴일, 임시공휴일, 대체공휴일 중 평일인 날)
HOLIDAYS = {
    20230123, 20230124, 20230301, 20230505, 20230529, 20230606, 20230815,
    20230928, 20230929, 20231002, 20231003, 20231009, 20231225,
    20241001, 20241003, 20241009,
}

# 업무시간대(컬럼 라벨 기준 9~18). 컬럼 'HH시'는 (HH-1)~HH시 구간으로 추정(공식 문서 미확인).
WORK_HOURS = list(range(9, 19))

HOUR_RE = re.compile(r"~?(\d{2})시")


def norm_hour_columns(df):
    """'~01시' / '01시' 두 형식을 모두 '01시'로 통일."""
    ren = {}
    for c in df.columns:
        m = HOUR_RE.fullmatch(str(c))
        if m:
            ren[c] = f"{m.group(1)}시"
    return df.rename(columns=ren)


def period_of(path: Path) -> str:
    s = path.stem.split("_")[-1]  # 202301
    return f"{s[:4]}-{s[4:6]}"


# ---------------------------------------------------------------------------
# 달력 정의 (회귀 분석용). 물량·속도 값과 무관하게 달력만으로 정의한다.
# ---------------------------------------------------------------------------
import datetime as _dt

# 2023년 법정 공휴일·대체공휴일·임시공휴일(평일 + 주말에 걸친 날 모두) + 2024-01-01(2023-12 말 연휴 판정용)
HOLIDAYS_ALL = {
    20230101,                                   # 신정(일)
    20230121, 20230122, 20230123, 20230124,     # 설 연휴(토~화, 24일은 대체공휴일)
    20230301,                                   # 삼일절(수)
    20230505,                                   # 어린이날(금)
    20230527, 20230529,                         # 부처님오신날(토), 대체공휴일(월)
    20230606,                                   # 현충일(화)
    20230815,                                   # 광복절(화)
    20230928, 20230929, 20230930,               # 추석 연휴(목~토)
    20231002,                                   # 임시공휴일(월)
    20231003,                                   # 개천절(화)
    20231009,                                   # 한글날(월)
    20231225,                                   # 성탄절(월)
    20240101,                                   # 2024 신정(월): 2023-12-29 의 '연휴 직전' 판정에 필요
}


def _d(i: int) -> "_dt.date":
    return _dt.date(i // 10000, i // 100 % 100, i % 100)


def _i(d: "_dt.date") -> int:
    return d.year * 10000 + d.month * 100 + d.day


def build_calendar(start: int = 20230101, end: int = 20231231, holidays=HOLIDAYS_ALL):
    """일자별 달력 플래그를 만든다.

    hol      : 공휴일(법정/대체/임시)인 날
    pre_hol  : '공휴일 연휴'의 직전 영업일
    post_hol : '공휴일 연휴'의 직후 영업일
    '공휴일 연휴' = 공휴일을 하나 이상 포함하는, 연속된 비영업일(토·일·공휴일) 묶음.
    예) 추석 2023: 9/28(목)~10/3(화) 묶음 → pre=9/27(수), post=10/4(수)
    """
    lo, hi = _d(start) - _dt.timedelta(days=15), _d(end) + _dt.timedelta(days=15)
    days = [lo + _dt.timedelta(days=k) for k in range((hi - lo).days + 1)]
    nonwork = {d: (d.weekday() >= 5 or _i(d) in holidays) for d in days}
    pre, post = set(), set()
    k = 0
    while k < len(days):
        if not nonwork[days[k]]:
            k += 1
            continue
        j = k
        while j + 1 < len(days) and nonwork[days[j + 1]]:
            j += 1
        block = days[k:j + 1]
        if any(_i(d) in holidays for d in block):          # 공휴일을 포함하는 묶음만 '연휴'
            p = k - 1
            while p >= 0 and nonwork[days[p]]:
                p -= 1
            q = j + 1
            while q < len(days) and nonwork[days[q]]:
                q += 1
            if p >= 0:
                pre.add(days[p])
            if q < len(days):
                post.add(days[q])
        k = j + 1
    rows = []
    for d in days:
        if start <= _i(d) <= end:
            rows.append(dict(일자=_i(d), hol=int(_i(d) in holidays and _d(start) <= d <= _d(end)),
                             pre_hol=int(d in pre), post_hol=int(d in post)))
    return rows
