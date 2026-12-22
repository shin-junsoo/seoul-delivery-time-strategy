"""01. 원천 데이터 다운로드 (이미 있으면 건너뜀).

- TOPIS 도로별 일자별 통행속도 (월별 xlsx)  : https://topis.seoul.go.kr/refRoom/openRefRoom_1.do
- 서울 생활물류 일별 택배 물량 (월별 csv)       : https://data.seoul.go.kr/dataVisual/seoul/SeoulConsumerLogistics.do
    OA-21867 서울 자치구 -> 서울 자치구,  OA-21865 전국 시도 -> 서울 자치구
- 서울 자치구 경계 GeoJSON                      : https://github.com/southkorea/seoul-maps (통계청 2013)

사용: python scripts/01_download.py [--years 2023] [--speed-months 1-12]
"""
import argparse
import os
import requests
from common import RAW

TOPIS_LIST = "https://topis.seoul.go.kr/refroom/selectRefRoomListASC.do"
TOPIS_FILE = "https://topis.seoul.go.kr/downloadFileRefRoom.do"
SEOUL_FILE = "https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do?&useCache=false"
GEO_BASE = "https://raw.githubusercontent.com/southkorea/seoul-maps/master/kostat/2013/json/"
GEO_FILES = {"seoul_gu_2013.json": "seoul_municipalities_geo.json",              # 상세 경계(면적, 인접 계산용)
             "seoul_gu_2013_simple.json": "seoul_municipalities_geo_simple.json"}  # 단순화 경계(앱 지도용)


def download_speed(year: int, months, s: requests.Session):
    out_dir = RAW / "speed_xlsx"
    out_dir.mkdir(parents=True, exist_ok=True)
    # blbdDivCd=06 : '도로별 일자별 통행속도' (xlsx). 폼 인코딩으로 보내야 한다(JSON은 빈 목록).
    rows = s.post(TOPIS_LIST, data={"blbdDivCd": "06", "bdwrDivCd": str(year),
                                     "mainBdwrRowNum": 12}, timeout=30).json()["rows"]
    for x in rows:
        m = int(x["months"])
        if m not in months or not x.get("apndFileNm"):
            continue
        out = out_dir / f"speed_{year}{m:02d}.xlsx"
        pq = RAW / "speed_parquet" / f"speed_{year}{m:02d}.parquet"
        if out.exists() or pq.exists():
            print("skip", out.name)
            continue
        r = s.post(TOPIS_FILE, data={"apndFileNm": x["apndFileNm"], "apndFilePathNm": x["apndFilePathNm"],
                                      "bdwrSeq": x["bdwrSeq"], "blbdDivCd": x["blbdDivCd"]}, timeout=300)
        out.write_bytes(r.content)
        print("speed", year, m, r.status_code, len(r.content))


def download_logistics(year: int, s: requests.Session):
    out_dir = RAW / "logistics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for oa, tag in (("OA-21867", "OD_SEOULGU"), ("OA-21865", "OD_SIDO_SEOULGU")):
        for m in range(1, 13):
            ym = f"{year}{m:02d}"
            out = out_dir / f"{tag}_{ym}.csv"
            if out.exists():
                continue
            r = s.post(SEOUL_FILE, data={"infId": oa, "seqNo": "", "seq": ym, "infSeq": "3"}, timeout=120)
            # 제공하지 않는 연월(생활물류는 2018~2023만 공개)이면 작은 오류 HTML이 오므로 저장하지 않는다.
            if len(r.content) < 10_000 or r.content.lstrip()[:5].lower() == b"<html":
                print("없음/오류, 저장 안 함:", tag, ym)
                continue
            out.write_bytes(r.content)
            print(tag, ym, r.status_code, len(r.content))


def download_geo(s: requests.Session):
    for local, remote in GEO_FILES.items():
        out = RAW / "geo" / local
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            out.write_bytes(s.get(GEO_BASE + remote, timeout=60).content)
            print("geo", local, out.stat().st_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2023])
    ap.add_argument("--speed-months", default="1-12")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.speed_months.split("-"))
    s = requests.Session()
    for y in a.years:
        download_speed(y, range(lo, hi + 1), s)
        download_logistics(y, s)
    download_geo(s)
