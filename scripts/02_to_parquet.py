"""02. 속도 xlsx(월 약 35MB, 읽기 약 1분)를 parquet으로 변환하고 컬럼 이름을 통일한다.

2023년 파일은 시간 컬럼이 '01시', 2024년 파일은 '~01시' 이므로 모두 '01시'로 맞춘다.
"""
import pandas as pd
from common import RAW, norm_hour_columns, period_of

if __name__ == "__main__":
    out_dir = RAW / "speed_parquet"
    out_dir.mkdir(parents=True, exist_ok=True)
    for x in sorted((RAW / "speed_xlsx").glob("speed_*.xlsx")):
        o = out_dir / (x.stem + ".parquet")
        if o.exists():
            print("skip", o.name)
            continue
        df = norm_hour_columns(pd.read_excel(x))
        df.to_parquet(o, index=False)
        print(period_of(x), df.shape)
