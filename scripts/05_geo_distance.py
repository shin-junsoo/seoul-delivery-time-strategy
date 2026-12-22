"""05. 자치구 경계에서 면적, 중심점, 인접 관계를 만들고 OSRM으로 구 중심점 간 도로 거리를 구한다.

출력 (data/processed):
  gu_geo.csv        구, 면적km2, lat, lon, 인접(쉼표 구분)
  road_km.csv       구x구 도로 거리(km), OSRM 공개 서버 (좌표만 전송)
  road_min.csv      구x구 OSRM 예상 소요(분) - 참고용
  adjacency_diff.csv  기존 수작업 인접 관계(main.py)와 경계 폴리곤 인접의 차이

인접 판정: 두 구 경계 좌표(소수 4자리 반올림)가 3개 이상 겹치면 인접. 면적은 위도 37.55도 기준 평면 근사.
"""
import itertools
import json
import math

import numpy as np
import pandas as pd
import requests
from common import RAW, PROC

# 기존 main.py 의 수작업 인접 관계 (비교용으로만 보관)
LEGACY_ADJ = {
    "종로구": ["중구", "서대문구", "은평구", "성북구", "동대문구"],
    "중구": ["종로구", "용산구", "성동구", "서대문구", "마포구", "동대문구"],
    "용산구": ["중구", "서초구", "성동구", "마포구", "동작구", "강남구", "영등포구"],
    "성동구": ["중구", "용산구", "강남구", "광진구", "동대문구"],
    "광진구": ["성동구", "강남구", "중랑구", "동대문구"],
    "동대문구": ["종로구", "중구", "성동구", "성북구", "중랑구", "광진구"],
    "중랑구": ["동대문구", "성북구", "노원구", "광진구", "강동구"],
    "성북구": ["종로구", "은평구", "강북구", "동대문구", "중랑구", "노원구"],
    "강북구": ["성북구", "은평구", "노원구", "도봉구"],
    "도봉구": ["강북구", "노원구"],
    "노원구": ["중랑구", "성북구", "강북구", "도봉구"],
    "은평구": ["종로구", "서대문구", "강북구", "성북구"],
    "서대문구": ["종로구", "은평구", "마포구"],
    "마포구": ["서대문구", "용산구", "은평구", "영등포구"],
    "양천구": ["강서구", "구로구", "영등포구"],
    "강서구": ["양천구", "마포구", "영등포구"],
    "구로구": ["양천구", "영등포구", "금천구"],
    "금천구": ["구로구", "동작구", "관악구"],
    "동작구": ["금천구", "영등포구", "서초구", "관악구", "용산구"],
    "관악구": ["금천구", "서초구", "동작구"],
    "서초구": ["관악구", "강남구", "동작구"],
    "강남구": ["서초구", "송파구", "성동구", "광진구", "용산구"],
    "송파구": ["강남구", "강동구", "광진구"],
    "강동구": ["송파구", "광진구", "중랑구"],
    "영등포구": ["마포구", "양천구", "강서구", "구로구", "금천구", "동작구"],
}

KX = 111.32 * math.cos(math.radians(37.55))
KY = 110.57


def build_geo():
    g = json.load(open(RAW / "geo" / "seoul_gu_2013.json", encoding="utf-8"))
    info = {}
    for f in g["features"]:
        name = f["properties"]["name"]
        geom = f["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        area = cx = cy = 0.0
        verts = set()
        for poly in polys:
            ring = poly[0]
            pts = [(lo * KX, la * KY) for lo, la in ring]
            a = sx = sy = 0.0
            for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
                c = x1 * y2 - x2 * y1
                a += c
                sx += (x1 + x2) * c
                sy += (y1 + y2) * c
            a /= 2
            area += abs(a)
            if a:
                cx += sx / (6 * a) * abs(a)
                cy += sy / (6 * a) * abs(a)
            verts |= {(round(lo, 4), round(la, 4)) for lo, la in ring}
        info[name] = dict(area=area, lon=cx / area / KX, lat=cy / area / KY, verts=verts)
    names = sorted(info)
    adj = {n: set() for n in names}
    for a, b in itertools.combinations(names, 2):
        if len(info[a]["verts"] & info[b]["verts"]) >= 3:
            adj[a].add(b)
            adj[b].add(a)
    geo = pd.DataFrame([(n, info[n]["area"], info[n]["lat"], info[n]["lon"], ",".join(sorted(adj[n])))
                        for n in names], columns=["구", "면적km2", "lat", "lon", "인접"])
    return geo, adj


def osrm_matrix(geo):
    coords = ";".join(f"{r.lon:.5f},{r.lat:.5f}" for r in geo.itertuples())
    url = f"https://router.project-osrm.org/table/v1/driving/{coords}?annotations=distance,duration"
    j = requests.get(url, timeout=60).json()
    if j.get("code") != "Ok":
        raise RuntimeError(j)
    km = pd.DataFrame(np.array(j["distances"]) / 1000, index=geo["구"], columns=geo["구"])
    mn = pd.DataFrame(np.array(j["durations"]) / 60, index=geo["구"], columns=geo["구"])
    return km, mn


if __name__ == "__main__":
    geo, adj = build_geo()
    geo.to_csv(PROC / "gu_geo.csv", index=False, encoding="utf-8-sig")
    print("구", len(geo), "면적 합 km2", round(geo["면적km2"].sum(), 1))

    old = {frozenset((a, b)) for a, ns in LEGACY_ADJ.items() for b in ns}
    new = {frozenset((a, b)) for a, ns in adj.items() for b in ns}
    rows = [("-".join(sorted(e)), "수작업에만 있음(오류 후보)") for e in sorted(old - new, key=sorted)]
    rows += [("-".join(sorted(e)), "폴리곤에만 있음(누락)") for e in sorted(new - old, key=sorted)]
    pd.DataFrame(rows, columns=["구쌍", "구분"]).to_csv(PROC / "adjacency_diff.csv", index=False, encoding="utf-8-sig")
    print("수작업", len(old), "폴리곤", len(new), "공통", len(old & new))

    if not (PROC / "road_km.csv").exists():
        km, mn = osrm_matrix(geo)
        km.to_csv(PROC / "road_km.csv", encoding="utf-8-sig")
        mn.to_csv(PROC / "road_min.csv", encoding="utf-8-sig")
        print("OSRM 거리 행렬 저장")
