"""03. 링크 단위 속도 -> 집계표.

링크 속도 v(km/h)와 링크 길이 d(m)로 '주행 시간 합' t = sum(d/v)와 '거리 합' w = sum(d)를 구해 둔다.
어떤 묶음의 10km 주행 소요(분) = 600 * t / w  (거리 가중 조화평균 속도의 역수).
산술평균 속도가 아니라 이 방식을 쓰는 이유: 짧은 링크와 긴 링크를 같은 비중으로 평균하면 구 평균이 왜곡된다.

출력 (data/processed):
  agg_gu_hour.csv      period, gu, h, t, w          평일(공휴일 제외), 도시고속도로 제외
  agg_roadtype_hour.csv period, type, h, t, w       평일(공휴일 제외), 4개 도로유형 전부
  agg_daytype_hour.csv  period, daytype, h, t, w    전체 일자를 평일/주말·휴일로 구분, 도시고속도로 제외
  daily_gu_work.csv     일자, gu, t, w              업무시간(9~18시 컬럼) 일별 구별 합, 전체 일자
"""
import numpy as np
import pandas as pd
from common import RAW, PROC, HOLIDAYS, WORK_HOURS, norm_hour_columns, period_of

HC = [f"{h:02d}시" for h in range(1, 25)]


def tw(df, cols=HC):
    V = df[cols].to_numpy(float)
    D = df["거리"].to_numpy(float)[:, None]
    ok = ~np.isnan(V)
    T = np.where(ok, D / np.where(ok, V, 1), 0.0)
    W = np.where(ok, D, 0.0)
    return T, W


def grouped(df, keys, cols=HC, hours=None):
    """keys 단위로 시간별 t, w를 합산해 long 형태로 반환."""
    hours = hours or list(range(1, 25))
    T, W = tw(df, cols)
    k = df[keys].reset_index(drop=True)
    tt = pd.DataFrame(T, columns=hours)
    ww = pd.DataFrame(W, columns=hours)
    t = pd.concat([k, tt], axis=1).groupby(keys).sum().stack().rename("t")
    w = pd.concat([k, ww], axis=1).groupby(keys).sum().stack().rename("w")
    out = pd.concat([t, w], axis=1)
    out.index = out.index.set_names(keys + ["h"])
    return out.reset_index()


if __name__ == "__main__":
    A, B, C, Dd = [], [], [], []
    for f in sorted((RAW / "speed_parquet").glob("speed_*.parquet")):
        p = period_of(f)
        d = norm_hour_columns(pd.read_parquet(f))
        d["weekend"] = d["요일"].isin(["토", "일"])
        d["holiday"] = d["일자"].isin(HOLIDAYS)
        d["평일"] = ~(d["weekend"] | d["holiday"])
        nh = d["기능유형구분"] != "도시고속도로"

        g = grouped(d[nh & d["평일"]], ["권역구분"])
        g.insert(0, "period", p)
        A.append(g.rename(columns={"권역구분": "gu"}))

        r = grouped(d[d["평일"]], ["기능유형구분"])
        r.insert(0, "period", p)
        B.append(r.rename(columns={"기능유형구분": "type"}))

        x = d[nh].assign(daytype=np.where(d[nh]["평일"], "평일", "주말·휴일"))
        c = grouped(x, ["daytype"])
        c.insert(0, "period", p)
        C.append(c)

        wc = [f"{h:02d}시" for h in WORK_HOURS]
        T, W = tw(d[nh], wc)
        dg = pd.DataFrame({"일자": d[nh]["일자"].to_numpy(), "gu": d[nh]["권역구분"].to_numpy(),
                           "t": T.sum(1), "w": W.sum(1)}).groupby(["일자", "gu"]).sum().reset_index()
        Dd.append(dg)
        print(p, len(d), flush=True)

    pd.concat(A).to_csv(PROC / "agg_gu_hour.csv", index=False, encoding="utf-8-sig")
    pd.concat(B).to_csv(PROC / "agg_roadtype_hour.csv", index=False, encoding="utf-8-sig")
    pd.concat(C).to_csv(PROC / "agg_daytype_hour.csv", index=False, encoding="utf-8-sig")
    pd.concat(Dd).to_csv(PROC / "daily_gu_work.csv", index=False, encoding="utf-8-sig")
    print("done")
