"""서울 배송 시간대 전략 대시보드 (Streamlit).

실행: streamlit run app.py
데이터: data/processed (scripts/01~06 으로 재생성 가능)
"""
import json
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sim_core import World, connected_subsets
from prediction_traffic import predicted_world, compare_dates

ROOT = Path(__file__).parent
P = ROOT / "data" / "processed"
WORK = list(range(9, 19))
MONTHS = [f"2023-{m:02d}" for m in range(1, 13)]
DOW = ["월", "화", "수", "목", "금", "토", "일"]

st.set_page_config(page_title="서울 배송 시간대 전략", layout="wide")


# ----------------------------------------------------------------- 데이터 로딩
# 캐시 키에 파일의 수정 시각·크기를 넣는다. 함수 코드가 그대로여도 데이터 파일이 바뀌면
# (예: Streamlit Cloud 가 GitHub 변경을 받아 앱을 갱신할 때) 이전 데이터를 캐시에서 꺼내지 않도록.
def file_stamp(*paths):
    return tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in paths)


@st.cache_data
def _read(name, stamp_key):
    return pd.read_csv(P / name, encoding="utf-8-sig")


def read(name):
    return _read(name, file_stamp(P / name))


@st.cache_data
def _stats(stamp_key):
    return json.load(open(P / "stats.json", encoding="utf-8"))


def stats():
    return _stats(file_stamp(P / "stats.json"))


@st.cache_data
def geojson():
    return json.load(open(ROOT / "data" / "raw" / "geo" / "seoul_gu_2013_simple.json", encoding="utf-8"))


def world():
    return _world(file_stamp(*(P / n for n in ("cost_gu_hour.csv", "road_km.csv", "vol_share.csv", "gu_geo.csv"))))


@st.cache_resource
def _world(stamp_key):
    c = read("cost_gu_hour.csv")
    wide = c[c["period"] == "2023"].pivot(index="gu", columns="h", values="cost")
    rk = pd.read_csv(P / "road_km.csv", index_col=0, encoding="utf-8-sig")
    share = read("vol_share.csv").set_index("gu")["비중%"]
    return World(wide, rk, read("gu_geo.csv"), share)


def model_world(date):
    from prediction_traffic import COEF_FILE
    return _model_world(date, file_stamp(COEF_FILE, P / "gu_geo.csv", P / "road_km.csv", P / "vol_share.csv"))


@st.cache_resource
def _model_world(date, stamp_key):
    return predicted_world(date)


def hl(h):
    """컬럼 라벨 h -> 구간 표기. 컬럼 'HH시'는 (HH-1)~HH시 구간(패턴으로 추정 후 작성자가 확인)."""
    return f"{h - 1:02d}～{h:02d}시"  # 전각 물결: 반각 ~ 두 개가 한 문자열에 있으면 마크다운 취소선으로 해석됨


def clock_label(hour):
    """실수 시각을 분 단위 시:분으로 표시. 8.5는 08:30이다."""
    if pd.isna(hour) or not np.isfinite(hour):
        return "—"
    minutes = int(np.floor(float(hour) * 60 + 0.5))
    days, minutes = divmod(minutes, 1440)
    h, m = divmod(minutes, 60)
    if float(hour) == 24:
        return "24:00"
    return (f"다음날 " if days == 1 else f"{days}일 후 " if days else "") + f"{h:02d}:{m:02d}"


def clock_table(table, columns):
    display = table.round(2).copy()
    for col in columns:
        if col in table:
            display[col] = table[col].map(clock_label)
    return display


def period_label(p):
    return "2023 연간(평일)" if p == "2023" else p


# ----------------------------------------------------------------- 사이드바
PAGES = ["1. 시간대·구별 지체", "2. 12개월 재현성", "3. 도로유형·평일/주말",
         "4. 택배 물량 vs 속도", "5. 우선 대응 구", "6. 배송 순회 시뮬레이터", "7. 데이터·방법·한계"]
# 바로가기 링크: 주소 뒤에 ?view=predict 를 붙이면 날짜별 예측 시뮬레이터를 예시 조건으로 연다 (포트폴리오 PPT 8페이지 예시)
if "page" not in st.session_state and st.query_params.get("view") == "predict":
    st.session_state["page"] = PAGES[5]
    st.session_state["predict_link"] = True
PREDICT_LINK = st.session_state.get("predict_link", False)
page = st.sidebar.radio("메뉴", ["한눈에 보기"] + PAGES, key="page")
st.sidebar.caption("분석 기준: 서울시 TOPIS 도로별 일자별 통행속도(링크 5천여 개), 평일·공휴일 제외, 도시고속도로 제외. "
                   "10km당 이동시간은 도로 통행속도를 이용해 10km 이동에 걸리는 시간으로 환산한 값입니다. 값이 클수록 느립니다.")

S = stats()


# ----------------------------------------------------------------- 한눈에 보기 (요약 화면)
if page == "한눈에 보기":
    import runpy
    runpy.run_path(str(ROOT / "views" / "한눈에_보기.py"), run_name="__main__")
# ----------------------------------------------------------------- 1. 시간대·구
elif page == PAGES[0]:
    st.title("1. 시간대·구별 지체")
    periods = ["2023"] + MONTHS + ["2024-10"]
    p = st.selectbox("기간", periods, format_func=period_label)
    c = read("cost_gu_hour.csv")
    cp = c[c["period"] == p]
    city = read("city_curve.csv")
    cc = city[city["period"] == p].set_index("h")["cost"]
    cmin, cmax = cc.idxmin(), cc.idxmax()
    wd = cc[WORK]
    a, b, d = st.columns(3)
    a.metric("최저 구간", hl(cmin), f"{cc[cmin]:.1f}분/10km", delta_color="off")
    b.metric("최고 구간", hl(cmax), f"{cc[cmax]:.1f}분/10km (+{(cc[cmax] / cc[cmin] - 1) * 100:.0f}%)", delta_color="off")
    d.metric("업무시간(08~18시) 격차", f"{(wd.max() / wd.min() - 1) * 100:.1f}%", f"최악 {hl(int(wd.idxmax()))}", delta_color="off")

    fig = go.Figure(go.Scatter(x=[hl(h) for h in cc.index], y=cc.values, mode="lines+markers", line=dict(color="#c0392b")))
    fig.add_vrect(x0=hl(17), x1=hl(19), fillcolor="#c0392b", opacity=0.08, line_width=0)
    fig.update_layout(title="서울 전체 시간대별 10km당 이동시간(분) — 음영: 저녁 피크", yaxis_title="분/10km", height=360, margin=dict(t=50, b=40))
    st.plotly_chart(fig, width="stretch")

    wide = cp.pivot(index="gu", columns="h", values="cost")
    order = wide[WORK].mean(axis=1).sort_values().index
    heat = px.imshow(wide.loc[order].values, x=[hl(h) for h in wide.columns], y=list(order), aspect="auto",
                     color_continuous_scale="YlOrRd", labels=dict(color="분/10km"), height=620)
    heat.update_layout(title="구 × 시간대 10km당 이동시간(분) — 위쪽일수록 낮 시간 평균이 빠름")
    st.plotly_chart(heat, width="stretch")

    gap = read("gap_by_gu.csv").set_index("gu")
    g = gap[p].sort_values(ascending=False)
    cl, cr = st.columns([1, 1])
    with cl:
        bar = px.bar(g.reset_index(), x=p, y="gu", orientation="h", height=620,
                     labels={p: "업무시간 내 시간대 격차(%)", "gu": ""}, color=p, color_continuous_scale="YlOrRd")
        bar.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False,
                          title="구별 업무시간 내 시간대 격차(%) = 최대/최소 − 1")
        st.plotly_chart(bar, width="stretch")
    with cr:
        mp = px.choropleth_map(g.reset_index(), geojson=geojson(), locations="gu", featureidkey="properties.name",
                               color=p, color_continuous_scale="YlOrRd", center=dict(lat=37.55, lon=126.99), zoom=9.3,
                               map_style="carto-positron", height=620, labels={p: "격차(%)"})
        mp.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="구별 업무시간 격차 지도")
        st.plotly_chart(mp, width="stretch")

    sel = st.selectbox("구 상세", list(order), index=list(order).index("강남구"))
    one = wide.loc[sel]
    f2 = go.Figure()
    f2.add_scatter(x=[hl(h) for h in one.index], y=one.values, name=sel, line=dict(color="#c0392b"))
    f2.add_scatter(x=[hl(h) for h in cc.index], y=cc.values, name="서울 전체", line=dict(color="#7f8c8d", dash="dot"))
    f2.update_layout(height=340, yaxis_title="분/10km", margin=dict(t=30))
    st.plotly_chart(f2, width="stretch")
    ww = one[WORK]
    st.info(f"{sel}: 업무시간 중 가장 빠른 구간 **{hl(int(ww.idxmin()))}**({ww.min():.1f}분) · 가장 느린 구간 **{hl(int(ww.idxmax()))}**({ww.max():.1f}분). "
            f"같은 10km가 최대 {ww.max() - ww.min():.1f}분 차이.")


# ----------------------------------------------------------------- 2. 재현성
elif page == PAGES[1]:
    st.title("2. 12개월 재현성")
    st.write("1개월(2024-10)로 본 패턴이 우연이 아닌지 2023년 12개월 전체로 확인했습니다.")
    city = read("city_curve.csv")
    fig = go.Figure()
    for m in MONTHS:
        d = city[city["period"] == m]
        fig.add_scatter(x=[hl(h) for h in d["h"]], y=d["cost"], name=m, mode="lines", line=dict(width=1.5), opacity=0.8)
    d = city[city["period"] == "2024-10"]
    fig.add_scatter(x=[hl(h) for h in d["h"]], y=d["cost"], name="2024-10", line=dict(color="black", width=3, dash="dash"))
    fig.update_layout(title="월별 서울 전체 시간대 곡선: 모양은 같고 피크 강도만 다름", yaxis_title="분/10km", height=400)
    st.plotly_chart(fig, width="stretch")
    cm = read("city_metrics.csv")
    sm = cm[cm["period"].isin(MONTHS)]
    c1, c2, c3 = st.columns(3)
    c1.metric("최저/최고 시각", f"{hl(int(sm['최저시'].mode()[0]))} / {hl(int(sm['최고시'].mode()[0]))}", "12개월 모두 동일", delta_color="off")
    c2.metric("전일 격차 범위", f"{sm['전일격차'].min():.0f}~{sm['전일격차'].max():.0f}%", "가을·겨울 피크 더 강함", delta_color="off")
    c3.metric("구별 순위 상관(월 vs 연)", f"{S['gap_rank_spearman_month_vs_year']['min']:.2f}~{S['gap_rank_spearman_month_vs_year']['max']:.2f}",
              f"평균 {S['gap_rank_spearman_month_vs_year']['mean']:.2f} · 2023 vs 2024-10: {S['gap_rank_spearman_2023_vs_2024-10']:.2f}", delta_color="off")
    gap = read("gap_by_gu.csv").set_index("gu")
    cols = MONTHS + ["2023", "2024-10"]
    gg = gap[cols].sort_values("2023", ascending=False)
    h = px.imshow(gg.values, x=[c[-2:] + "월" if c.startswith("2023-") else c for c in cols], y=list(gg.index), aspect="auto",
                  color_continuous_scale="YlOrRd", text_auto=".0f", height=650, labels=dict(color="격차%"))
    h.update_layout(title="구별 업무시간 격차(%) — 월별 / 2023 연간 / 2024-10")
    st.plotly_chart(h, width="stretch")
    st.markdown("**시뮬레이션 재현성(기준 시나리오: 구 4개, 하루 80건, 건당 3분)**")
    r = read("repro_sim.csv").rename(columns={"순서절감": "교통 반영 순서 최적화 절감(%, 거리 최소 순서 대비)", "s6": "6시 시작 효과(%)", "s13": "13시 시작 효과(%)", "최대": "묶음별 최대 절감(%)", "주행분": "평균 주행(분)"})
    st.dataframe(r.round(2), hide_index=True, width="stretch")


# ----------------------------------------------------------------- 3. 도로유형·요일
elif page == PAGES[2]:
    st.title("3. 도로유형 · 평일/주말")
    rt = read("roadtype_curve.csv")
    f = px.line(rt, x=rt["h"].map(hl), y="cost", color="type", height=380, labels={"x": "", "cost": "분/10km", "type": "도로유형"})
    f.update_layout(title="도로유형별 시간대 곡선(2023, 평일)")
    st.plotly_chart(f, width="stretch")
    rows = []
    for t, d in rt.groupby("type"):
        d = d.set_index("h")["cost"]
        rows.append(dict(도로유형=t, 최저=d.min(), 최고=d.max(), 증가율=f"+{(d.max() / d.min() - 1) * 100:.0f}%",
                         낮_평균=d[WORK].mean(), 업무시간격차=f"{(d[WORK].max() / d[WORK].min() - 1) * 100:.0f}%"))
    st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, width="stretch")
    st.caption("도시고속도로는 빨라서 구 평균을 끌어올리므로 구별 분석에서는 제외했습니다. 주간선은 빠르지만 피크 타격이 크고, 이면도로(기타)는 항상 느리지만 변화가 작습니다.")
    dt = read("daytype_curve.csv")
    f2 = px.line(dt, x=dt["h"].map(hl), y="cost", color="daytype", height=360, labels={"x": "", "cost": "분/10km", "daytype": ""})
    f2.update_layout(title="평일 vs 주말·휴일(2023, 도시고속도로 제외)")
    st.plotly_chart(f2, width="stretch")
    pv = dt.pivot(index="h", columns="daytype", values="cost")
    diff = (pv["평일"] - pv["주말·휴일"])
    st.info(f"평일과 주말의 차이는 아침({hl(int(diff.loc[8:10].idxmax()))}: +{diff.loc[8:10].max():.1f}분)과 저녁({hl(int(diff.loc[17:20].idxmax()))}: +{diff.loc[17:20].max():.1f}분) 피크에 집중됩니다. "
            f"낮 12~15시 구간에서는 차이가 {diff.loc[13:15].abs().max():.1f}분 이내로 거의 없습니다.")


# ----------------------------------------------------------------- 4. 물량 vs 속도
elif page == PAGES[3]:
    st.title("4. 택배 물량 vs 속도: 큰 연관은 확인되지 않음")
    st.write("가설: 택배 물량이 많은 날은 도로가 더 막힌다. 2023년 365일, 일별 서울 도착 물량(서울을 포함한 전 시도 → 서울 구)과 "
             "업무시간 10km당 이동시간를 결합해 **요일·월·공휴일·연휴 전후를 통제하는 회귀**로 검토했습니다.")
    rg = read("regression_results.csv")
    dg = json.load(open(P / "regression_diagnostics.json", encoding="utf-8"))
    main = rg[rg["모형"].str.startswith("M3")].iloc[0]
    m2 = rg[rg["모형"].str.startswith("M2")].iloc[0]
    s1 = rg[rg["모형"].str.startswith("S1")].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("주 모형 M3 (날짜 특성 모두 통제)", f"{main['계수_분per10만건']:+.3f}분", f"95% CI {main['CI하한']:+.2f} ~ {main['CI상한']:+.2f} (0 포함)", delta_color="off")
    c2.metric("M2 (요일·월만 통제)", f"{m2['계수_분per10만건']:+.3f}분", f"95% CI {m2['CI하한']:+.2f} ~ {m2['CI상한']:+.2f}", delta_color="off")
    c3.metric("S1 (M3, 평일만)", f"{s1['계수_분per10만건']:+.3f}분", f"95% CI {s1['CI하한']:+.2f} ~ {s1['CI상한']:+.2f}", delta_color="off")
    st.caption("값 = 같은 조건에서 일 물량이 10만 건 많을 때 10km당 이동시간(분)의 차이. 신뢰구간은 HAC(Newey-West) 표준오차 기준.")

    f = go.Figure()
    y = list(rg["모형"])[::-1]
    f.add_trace(go.Scatter(x=list(rg["계수_분per10만건"])[::-1], y=y, mode="markers",
                           error_x=dict(type="data", symmetric=False, array=list((rg["CI상한"] - rg["계수_분per10만건"]))[::-1],
                                        arrayminus=list((rg["계수_분per10만건"] - rg["CI하한"]))[::-1]),
                           marker=dict(size=10, color="#c0392b")))
    f.add_vline(x=0, line_dash="dot", line_color="gray")
    f.update_layout(height=380, title="물량이 10만 건 늘어나면, 10km당 이동시간은 얼마나 달라질까? — 추정치와 95% 신뢰구간", xaxis_title="10km당 이동시간 변화(분) · 물량 10만 건 증가 시",
                    margin=dict(l=10, t=50))
    st.plotly_chart(f, width="stretch")
    st.dataframe(rg[["모형", "n", "계수_분per10만건", "CI하한", "CI상한", "p값"]].round(3), hide_index=True, width="stretch")

    dwk = read("join_dow.csv")
    spread = (dwk.loc[dwk["dow"] == 0, "vol"].iloc[0] - dwk.loc[dwk["dow"] == 4, "vol"].iloc[0]) / 1e5
    cm23 = read("city_metrics.csv").set_index("period").loc["2023"]
    peak = cm23["cost18"] - cm23["cost13"]
    st.info(
        f"**실무적 크기**: 월요일과 금요일의 평균 물량 차이는 약 {spread * 10:.0f}만 건입니다. "
        f"주 모형의 신뢰구간 상한({main['CI상한']:+.2f}분/10만 건)을 적용해도 이 차이가 만드는 소요 차이는 최대 약 {main['CI상한'] * spread:.1f}분/10km이고, "
        f"업무시간 안에서 시간대(13시→18시)가 만드는 차이 {peak:.1f}분/10km보다 훨씬 작습니다.")
    st.warning(
        "**해석 주의**: 날짜 특성을 통제한 *연관성*이며 인과 효과가 아닙니다. 날씨·전체 교통량이 통제되지 않았고, 서울 전체 일 단위 분석이라 시간대 효과는 볼 수 없습니다(구별 결과는 아래 '구별 분석'). "
        "신뢰구간이 0을 포함하되 폭이 있으므로 '정확히 0'이 아니라 '큰 양의 관계는 확인되지 않았고, 상한은 10만 건당 약 0.15분 수준'으로 읽어야 합니다. "
        "또한 물량 변동의 약 91%가 날짜 특성(요일·월·휴일)으로 설명되어, 날짜 특성으로 설명되지 않는 물량 변동이 작아 추정이 불확실합니다."
    )

    # ---- 구별 분석 (scripts/08_regression_gu.py)
    st.divider()
    st.subheader("구별 분석: M3를 25개 구에 각각 적용")
    st.write("서울 전체에서 큰 관계가 없었다면 구마다 보면 어떨까요? 구 g의 일 도착 물량이 **1만 건** 많은 날 구 g의 업무시간 10km당 이동시간가 얼마나 다른지, "
             "주 모형 M3와 같은 식(요일·월·공휴일·연휴 전후 통제, HAC 표준오차)으로 구별로 따로 추정했습니다.")
    gs = read("regression_gu_sensitivity.csv")
    scen = list(gs["시나리오"].unique())
    sc_sel = st.radio("2023-01-22 처리 방식", scen, index=[i for i, s in enumerate(scen) if "기본" in s][0], horizontal=True,
                      help="이 날 8개 구(강북·노원·동작·서대문·용산·은평·종로·중구)는 물량 csv에 행이 없고 나머지 17개 구는 물량이 0으로 기록돼 있습니다. "
                           "S1 = 8개 구를 0으로 채움, S2 = 8개 구만 제외, S3 = 25개 구 모두에서 이 날을 제외(기본). 어느 쪽이 맞는지는 확인하지 못했습니다.")
    gr = gs[gs["시나리오"] == sc_sel].sort_values("계수_분per만건").reset_index(drop=True)
    n_gu = len(gr)
    a, b, c, d = st.columns(4)
    a.metric("원 p<0.05인 구", f"{int(gr['유의_원p'].sum())} / {n_gu}",
             help=f"모든 귀무가설이 참이고 검정이 적절하다면 보정 전 기대 거짓 양성 수는 0.05×{n_gu}=약 {0.05 * n_gu:.2f}개입니다.")
    b.metric("Holm 보정 후 유의", f"{int((gr['p_holm'] < 0.05).sum())} / {n_gu}", f"최소 보정 p = {gr['p_holm'].min():.2f}", delta_color="off")
    c.metric("BH 보정 후 유의", f"{int(gr['유의_BH'].sum())} / {n_gu}", f"최소 보정 p = {gr['p_BH'].min():.2f}", delta_color="off")
    d.metric("양(+) 계수인 구", f"{int((gr['계수_분per만건'] > 0).sum())} / {n_gu}", f"구별 n = {int(gr['n'].min())}" + (f"~{int(gr['n'].max())}" if gr['n'].min() != gr['n'].max() else "") + "일", delta_color="off")

    fz = go.Figure(go.Scatter(
        x=gr["계수_분per만건"], y=gr["gu"], mode="markers",
        error_x=dict(type="data", symmetric=False, array=list(gr["CI상한"] - gr["계수_분per만건"]),
                     arrayminus=list(gr["계수_분per만건"] - gr["CI하한"]), color="#bdc3c7"),
        marker=dict(size=9, color=["#c0392b" if s else "#7f8c8d" for s in gr["유의_원p"]])))
    fz.add_vline(x=0, line_dash="dot", line_color="gray")
    fz.update_layout(height=650, title="구별 물량이 1만 건 늘어날 때의 10km당 이동시간 변화(분) — 빨강: 보정 전 p<0.05, 막대: 구별 개별 95% 신뢰구간",
                     xaxis_title="10km당 이동시간 변화(분) · 물량 1만 건 증가 시", margin=dict(l=10, t=50))
    st.plotly_chart(fz, width="stretch")

    mg = px.choropleth_map(gr, geojson=geojson(), locations="gu", featureidkey="properties.name", color="계수_분per만건",
                           color_continuous_scale="RdBu_r", color_continuous_midpoint=0, center=dict(lat=37.55, lon=126.99), zoom=9.3,
                           map_style="carto-positron", height=520, labels={"계수_분per만건": "분/만 건"})
    mg.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="구별 계수 지도 (빨강 = 물량 많은 날 느림, 파랑 = 빠름. 대부분 통계적으로 0과 구분되지 않음)")
    st.plotly_chart(mg, width="stretch")

    tbl = gr.sort_values("p값")[["gu", "n", "계수_분per만건", "CI하한", "CI상한", "p값", "p_holm", "p_BH"]]
    tbl.columns = ["구", "n", "계수(분/만 건)", "CI하한", "CI상한", "p값", "Holm 보정 p", "BH 보정 p"]
    st.dataframe(tbl.round(3), hide_index=True, width="stretch")
    top = gr.sort_values("p값").iloc[0]
    st.info(f"**{sc_sel}**: 보정 후 유의한 구는 없습니다. 원 p값이 가장 작은 구는 {top['gu']}(계수 {top['계수_분per만건']:+.2f}분/만 건, "
            f"p={top['p값']:.3f})이지만 Holm 보정 p={top['p_holm']:.2f}, BH 보정 p={top['p_BH']:.2f}입니다. "
            "구별 신뢰구간이 넓어서 '관계가 없다'가 아니라 '이 자료로는 입증되지 않았다'로 읽어야 합니다.")
    st.warning(
        "**해석 주의**: ① 표시된 95% 신뢰구간은 구별 개별 구간이며 25개 구를 동시에 본 다중검정 보정 구간이 아닙니다. 그래서 구간이 0을 제외해도 보정 p는 유의하지 않을 수 있습니다. "
        "② 구 자신의 물량만 설명변수로 썼고 서울 전체·인접 구 물량은 넣지 않았습니다. 연관성이며 인과 효과가 아닙니다. "
        "③ 2023-01-22는 서울 열린데이터광장 안내(값이 3 이하이면 NULL 처리)와 파일 내용이 맞지 않아 물량이 정확한 0인지 확인하지 못했습니다. "
        "처리 방식을 바꾸면 계수가 달라지며, 특히 중구가 가장 민감합니다. 양(+) 계수가 많은 방향성도 이 하루에 일부 기대고 있습니다."
    )

    with st.expander("모형 선택에 따라 결과가 달라진 과정 (이전 상관 분석 포함)", expanded=False):
        st.markdown("""
- **휴일을 통제하지 않으면 양의 연관이 크게 나타납니다**(M1, M2: 약 +0.16분, 신뢰구간이 0을 벗어남). 공휴일에는 물량이 적고(평균 약 17만 건 vs 118만 건) 도로도 한산하기 때문입니다. 이는 일반적인 평일의 관계와 구분해서 해석해야 하는 연관입니다.
- 공휴일·연휴 전후를 모형에 넣으면(M3) 추정치가 +0.16 → +0.07로 줄고 0을 포함하게 됩니다. 결과가 모형 설정에 민감하다는 뜻입니다.
- 평일만 보면(S1, S2) 점추정은 약 −0.02~−0.03이고 신뢰구간은 −0.21~+0.15까지 넓습니다.
- 이전 방식(요일 평균 제거 + 물량 하위 10% 제외, S3)은 −0.003으로 좁은 구간을 주지만, 임의의 제외 기준에 의존하므로 주 결과로 쓰지 않습니다.
""")
        m = read("daily_city.csv")
        m["요일"] = m["dow"].map(lambda i: DOW[i])
        f2 = px.scatter(m, x="vol", y="cost", color="요일", category_orders={"요일": DOW}, height=400,
                        labels={"vol": "일별 도착 물량(건)", "cost": "업무시간 10km당 이동시간(분)"})
        f2.update_layout(title="일별 물량 vs 업무시간 10km당 이동시간 (365일)")
        volume_ticks = list(range(0, int(m["vol"].max()) + 500_000, 500_000))
        f2.update_xaxes(tickmode="array", tickvals=volume_ticks,
                        ticktext=["0" if v == 0 else f"{v // 10_000}만" for v in volume_ticks])
        st.plotly_chart(f2, width="stretch")
        dw = read("join_dow.csv")
        dw["요일"] = dw["dow"].map(lambda i: DOW[i])
        fig = go.Figure()
        fig.add_bar(x=dw["요일"], y=dw["vol"], name="평균 물량", yaxis="y")
        fig.add_scatter(x=dw["요일"], y=dw["cost"], name="10km당 이동시간(분)", yaxis="y2", line=dict(color="#c0392b"))
        fig.update_layout(height=340, yaxis=dict(title="평균 물량(건)"), yaxis2=dict(title="분/10km", overlaying="y", side="right"),
                          title="요일별: 월요일 물량이 가장 많은데 속도는 오히려 빠름")
        st.plotly_chart(fig, width="stretch")
        gc = read("join_gu_corr.csv").sort_values("corr")
        fg = px.bar(gc, x="corr", y="gu", orientation="h", height=600, labels={"corr": "상관(구·요일 평균 제거, 이전 방식)", "gu": ""})
        fg.update_layout(title=f"구별 상관(이전 방식): {gc['corr'].min():+.2f} ~ {gc['corr'].max():+.2f}")
        st.plotly_chart(fg, width="stretch")
        st.caption("구별 상관은 휴일 더미 없이 물량 하위 10%를 제외한 이전 방식이라 참고용입니다. 날짜 특성을 통제한 구별 회귀는 위의 '구별 분석'을 보세요.")


# ----------------------------------------------------------------- 5. 우선 대응
elif page == PAGES[4]:
    st.title("5. 우선 대응 구")
    st.write("**시간대 격차**(시간대 전략의 효과 크기)와 **물량 비중**(영향받는 배송 규모)을 함께 봅니다.")
    pr = read("priority.csv")
    colors = {"1순위(격차 큼·물량 큼)": "#c0392b", "시간 민감(격차 큼·물량 작음)": "#e67e22",
              "물량 중심(격차 작음·물량 큼)": "#2980b9", "후순위": "#95a5a6"}
    f = px.scatter(pr, x="업무격차%", y="물량비중%", text="gu", color="분류", color_discrete_map=colors, height=560)
    f.update_traces(textposition="top center", marker=dict(size=11))
    f.add_vline(x=S["priority_median_gap"], line_dash="dot", line_color="gray")
    f.add_hline(y=S["priority_median_share"], line_dash="dot", line_color="gray")
    f.update_layout(title="업무시간 격차 × 2023 도착 물량 비중 (점선: 중앙값)")
    st.plotly_chart(f, width="stretch")
    t = pr.sort_values(["분류", "업무격차%"], ascending=[True, False])
    st.dataframe(t.round(1), hide_index=True, width="stretch")
    first = ", ".join(pr[pr["분류"].str.startswith("1순위")].sort_values("업무격차%", ascending=False)["gu"])
    st.info(f"1순위 구: {first}. 이 구들에 시간대 전략(피크 회피, 오전 우선 방문)을 먼저 적용하면 영향 물량과 효과가 모두 큽니다. "
            "'시간 민감' 구(예: 금천, 중구)는 물량이 작아도 한 번의 배송 지연 폭이 큽니다.")
    mp = px.choropleth_map(pr, geojson=geojson(), locations="gu", featureidkey="properties.name", color="분류",
                           color_discrete_map=colors, center=dict(lat=37.55, lon=126.99), zoom=9.3, map_style="carto-positron", height=560)
    mp.update_layout(margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(mp, width="stretch")
    st.caption("분류 기준은 중앙값 분할이라 경계 근처 구는 분류가 바뀔 수 있습니다. 물량은 2023년 서울 도착 총량(서울을 포함한 전 시도 → 서울 구) 기준입니다.")


# ----------------------------------------------------------------- 6. 시뮬레이터
elif page == PAGES[5]:
    st.title("6. 배송 순회 시뮬레이터")
    st.write("기사 1명이 선택한 구들을 하루에 한 번씩 순회한다고 가정하고, **방문 순서와 시작 시간**에 따른 총 주행 시간을 비교합니다.")
    st.warning("**검증 수준** — 계산이 모델대로 동작하는지는 테스트(시뮬레이터 21개, 날짜별 예측 연결 3개)로 확인했습니다. 그러나 모델의 가정(하루 건수, 건당 정차 시간, "
               "구 순회 구조, 구 내 주행거리 근사)은 **실제 배송 데이터로 검증되지 않았습니다.** "
               "교통 예측을 사용하더라도 실제 배송 완료시간을 보장하지 않습니다. 분·% 값은 *조건을 바꿨을 때의 상대 비교*로 해석하세요.", icon="⚠️")
    traffic_mode = st.radio("교통 정보", ["과거 평균", "날짜별 모델 예측"], index=int(PREDICT_LINK), horizontal=True)
    compare_enabled = False
    if traffic_mode == "날짜별 모델 예측":
        target_date = st.date_input("예측 대상 날짜", value=dt.date(2027, 3, 5) if PREDICT_LINK else dt.date(2027, 1, 4),
                                    min_value=dt.date(2022, 1, 1), max_value=dt.date(2030, 12, 31))
        compare_enabled = st.checkbox("다른 날짜와 배송시간 비교")
        if compare_enabled:
            comparison_date = st.date_input("비교 날짜", value=min(target_date + dt.timedelta(days=1), dt.date(2030, 12, 31)),
                                            min_value=dt.date(2022, 1, 1), max_value=dt.date(2030, 12, 31))
        st.caption("2023년 교통 패턴을 선택한 날짜의 달력에 적용한 예상 교통입니다. "
                   "배송 건수 배분은 기존 2023년 물량 비중을 사용합니다. 임시공휴일은 달력 패키지의 반영 범위에 따릅니다.")
        st.caption("당일 자정까지 완료 가능한 방문 순서만 비교합니다. 미래의 날씨·사고·도로 변화는 반영하지 않습니다.")
        try:
            w = model_world(target_date.isoformat())
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
            st.stop()
    else:
        w = world()
        st.caption("2023년 평일·공휴일 제외 평균 교통을 사용합니다.")
    c1, c2 = st.columns([2, 1])
    with c1:
        sel = st.multiselect("순회할 구 (2~5개)", w.names, max_selections=5,
                             default=["서초구", "강남구", "송파구", "성동구"] if PREDICT_LINK else ["강남구", "서초구", "송파구", "강동구"])
    with c2:
        start = st.select_slider("시작 시각", options=[h / 2 for h in range(10, 29)], value=9.0,
                                 format_func=clock_label)
    c3, c4 = st.columns(2)
    n_total = c3.slider("하루 총 배송 건수(구별 물량 비중으로 배분)", 30, 250, 80, 10)
    s_min = c4.slider("건당 정차 시간(분)", 1.0, 8.0, 3.0, 0.5)
    if len(sel) < 2:
        st.info("구를 2개 이상 선택하세요.")
        st.stop()
    # 인접 연결 확인
    seen, stack = set(), [sel[0]]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        stack += [y for y in w.adj[x] if y in sel and y not in seen]
    if len(seen) < len(sel):
        st.warning("선택한 구가 서로 인접하게 이어지지 않습니다. 계산은 되지만 현실적인 담당 구역이 아닐 수 있습니다.")

    if compare_enabled:
        st.subheader("날짜별 배송시간 비교")
        st.caption("같은 구·배송 건수·정차시간·출발시각에서 각 날짜의 최적 방문 순서를 따로 계산합니다. 총 소요시간은 주행과 정차를 포함합니다.")
        try:
            summary, date_curves = compare_dates(target_date.isoformat(), comparison_date.isoformat(),
                                                 sel, n_total, s_min, start, world_loader=model_world)
            summary_display = clock_table(summary, ["시작 시각", "종료 시각"])
            st.dataframe(summary_display, hide_index=True, width="stretch")
            if summary["총 소요(분)"].notna().all():
                first, second = summary["총 소요(분)"].tolist()
                delta = second - first
                st.metric("비교 날짜 − 기준 날짜 총 소요시간", f"{delta:+.1f}분",
                          help="음수이면 비교 날짜가 더 빠릅니다. 각 날짜의 예측값으로 계산한 시나리오 차이입니다.")
                if abs(delta) < 0.05:
                    st.info("두 날짜의 예측 총 소요시간이 거의 같습니다. 달력 특성이 같으면 모델 예측도 같을 수 있습니다.")
            else:
                st.info("당일 완료 불가능한 날짜는 소요시간 차이를 계산하지 않습니다. 배송 조건을 조정해 보세요.")
            date_curves_display = clock_table(date_curves, ["시작", "종료"])
            st.plotly_chart(px.line(date_curves_display, x="시작", y="주행분", color="날짜", markers=True,
                                    labels={"시작": "시작 시각", "주행분": "예상 주행시간(분)"},
                                    title="날짜별 시작 시각과 최적 주행시간"), width="stretch")
            st.caption("당일 완료 불가능한 시작 시각은 표시하지 않습니다. 날짜별 결과 차이는 실측 개선 효과가 아닌 모델 기반 비교입니다.")
        except (ValueError, FileNotFoundError) as exc:
            st.error(f"날짜 비교를 계산할 수 없습니다: {exc}")

    try:
        e = w.evaluate(sel, n_total, s_min, start)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()
    if e["excluded"]:
        st.info(f"자정을 넘기는 방문 순서 {e['excluded']}개를 비교에서 제외했습니다. 아래 비교는 당일 완료 가능한 순서 기준입니다.")
    drv, fin = e["drive"], e["finish"]
    ib, io, iw = e["ib"], e["io"], e["iw"]
    names = lambda p: " → ".join(w.names[i] for i in p)  # noqa: E731
    work_h = fin[io] - start
    a, b, c, d = st.columns(4)
    a.metric("최적 순서 주행", f"{drv[io]:.0f}분", f"거리 최소 순서 대비 {(drv[io] / drv[ib] - 1) * 100:+.1f}%", delta_color="inverse")
    b.metric("최악 순서 대비", f"{(1 - drv[io] / drv[iw]) * 100:.1f}% 절감", f"{drv[iw] - drv[io]:.0f}분", delta_color="off")
    c.metric("평균(무작위) 대비", f"{(1 - drv[io] / drv.mean()) * 100:.1f}% 절감", f"{drv.mean() - drv[io]:.0f}분", delta_color="off")
    work_minutes = int(np.floor(work_h * 60 + 0.5))
    d.metric("총 근무시간(정차 포함)", f"{work_minutes // 60}시간 {work_minutes % 60:02d}분", f"종료 {clock_label(fin[io])}", delta_color="off")
    if work_h > 10:
        st.error("총 근무시간이 10시간을 넘습니다. 건수를 줄이거나 담당 구를 줄여야 현실적인 조건입니다.")
    tbl = pd.DataFrame({"구분": ["최적(교통 반영)", "거리 최소 순서(교통 무시)", "최악"], "순서": [names(e["perms"][i]) for i in (io, ib, iw)],
                        "주행(분)": [drv[i] for i in (io, ib, iw)], "종료 시각": [fin[i] for i in (io, ib, iw)]})
    st.dataframe(clock_table(tbl, ["종료 시각"]), hide_index=True, width="stretch")

    _, _, trace = w.run(e["perms"][io], start, e["load"], with_trace=True)
    fig = go.Figure()
    for lab, col, key in (("이동", "#7f8c8d", "이동분"), ("구 내 주행", "#2980b9", "구내주행분"), ("정차", "#27ae60", "정차분")):
        base, xs = [], []
        for t in trace:
            if key == "이동":
                base.append(t["도착"] - t["이동분"] / 60)
            elif key == "구내주행분":
                base.append(t["도착"])
            else:
                base.append(t["도착"] + t["구내주행분"] / 60)
            xs.append(t[key] / 60)
        fig.add_bar(y=[t["구"] for t in trace], x=xs, base=base, orientation="h", name=lab, marker_color=col,
                    customdata=[[clock_label(b), clock_label(b + x), x * 60] for b, x in zip(base, xs)],
                    hovertemplate="%{y}<br>%{customdata[0]} ~ %{customdata[1]}<br>%{customdata[2]:.1f}분<extra>%{fullData.name}</extra>")
    fig.add_vrect(x0=17, x1=19, fillcolor="#c0392b", opacity=0.10, line_width=0, annotation_text="저녁 피크", annotation_position="top left")
    ticks = list(range(int(start), int(np.ceil(fin[io])) + 1))
    fig.update_layout(barmode="overlay", height=300, xaxis_title="시각",
                      xaxis=dict(tickmode="array", tickvals=ticks, ticktext=[clock_label(t) for t in ticks]), yaxis=dict(autorange="reversed"),
                      title="최적 순서 타임라인 (구 내 주행·정차는 구 단위 평균 모델)", margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")

    st.subheader("시작 시각에 따른 총 주행 시간")
    sc = w.start_curve(sel, n_total, s_min, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
    if sc["주행분"].isna().any():
        st.info("일부 시작 시각은 자정 전 완료 가능한 순서가 없어 비교에서 제외했습니다.")
    sc = sc.dropna(subset=["주행분"]).copy()
    if sc.empty:
        st.warning("당일 완료 가능한 시작 시각이 없습니다.")
        st.stop()
    reference = 9 if sc["시작"].eq(9).any() else float(sc["시작"].min())
    if reference != 9:
        st.caption(f"9시 출발은 당일 완료가 불가능하여 {reference:g}시 출발을 비교 기준으로 사용합니다.")
    comparison_label = f"{reference:g}시 대비(%)"
    base = float(sc.loc[sc["시작"] == reference, "주행분"].iloc[0])
    sc[comparison_label] = (sc["주행분"] / base - 1) * 100
    fig2 = go.Figure()
    fig2.add_bar(x=sc["시작"].map(clock_label), y=sc["주행분"], marker_color=["#27ae60" if v < 0 else "#c0392b" for v in sc[comparison_label]],
                 text=[f"{v:+.1f}%" for v in sc[comparison_label]], textposition="outside")
    fig2.update_layout(height=360, xaxis_title="시작 시각", yaxis_title="총 주행(분, 최적 순서)", title=f"초록={clock_label(reference)} 시작보다 빠름, 빨강=느림",
                       yaxis_range=[sc["주행분"].min() * 0.9, sc["주행분"].max() * 1.08])
    st.plotly_chart(fig2, width="stretch")
    sc_display = clock_table(sc, ["시작", "종료"])
    sc_display["근무시간"] = sc["근무시간"].map(lambda x: f"{int(round(x * 60)) // 60}시간 {int(round(x * 60)) % 60:02d}분")
    st.dataframe(sc_display, hide_index=True, width="stretch")
    st.caption("주의: 구 내 주행거리, 정차 시간, 구 순회 구조는 실측으로 검증되지 않은 가정입니다. 절대값보다 순서/시작 시간 간의 상대 비교로 해석하세요. "
               "종료 시각이 19시를 넘기면 저녁 피크를 포함합니다. 가정이 바뀌어도 결론이 유지되는지는 아래 '가정 민감도'를 보세요.")

    # ------------------------------------------------------------- 가정 민감도 (구 7번 메뉴를 시뮬레이터에 통합)
    st.divider()
    st.subheader("가정 민감도: 가정이 바뀌어도 결론이 유지되는가")
    st.markdown("""
**왜 필요한가?** 위 시뮬레이터에 넣는 하루 배송 건수 N, 건당 정차 시간 s, 순회할 구 수 K는 **실측값이 아니라 가정**입니다.
실제 배송 기록이 없어 이 가정이 맞는지 직접 확인할 수 없습니다. 그래서 가정을 넓은 범위(48개 조합)로 바꿔 가며 다시 계산해,
**어떤 가정을 고르든 결론의 방향(이른 시작이 유리한가, 교통 반영 순서 최적화의 추가 효과가 작은가)이 같은지**를 확인합니다.
방향이 유지되면 결론은 특정 가정값에 기대지 않는 것이고, 뒤집히면 그 결론은 가정에 달린 것입니다.
""")
    g = read("grid_results.csv")
    F = g[g["실현"]]
    a, b, c = st.columns(3)
    a.metric("교통 반영 순서 최적화 절감(거리 최소 순서 대비, 현실적 조합 평균)", f"{F['순서절감'].mean():.2f}%", f"범위 {F['순서절감'].min():.2f}~{F['순서절감'].max():.2f}%", delta_color="off")
    b.metric("6시 시작 효과", f"{F['s6'].mean():.1f}%", f"범위 {F['s6'].min():.1f}~{F['s6'].max():.1f}%", delta_color="off")
    c.metric("13시 시작 효과", f"{F['s13'].mean():+.1f}%", f"범위 {F['s13'].min():+.1f}~{F['s13'].max():+.1f}%", delta_color="off")
    st.caption(f"현실적 조합 = 9시 시작 기준 근무 10시간 이하 ({len(F)}/{len(g)}개). 아래 결과는 위에서 설정한 입력값과 무관하게 미리 계산된 값입니다.")
    st.markdown(f"""
- **교통 반영 순서 최적화(거리 최소 순서 대비)는 어떤 가정에서도 작습니다**(전체 조합 최대 평균 {g['순서절감'].max():.1f}%). 순서가 상관없다는 뜻은 아닙니다. 아무 순서로 돌면 최적보다 현실적 조합 평균 {F['무작위순서'].mean():.1f}% 더 걸리며, 거리 기준 순서만으로 그 손해를 거의 없앨 수 있습니다.
- **이른 시작은 현실적 조합 전부에서 이득**입니다(작업량이 적을수록 효과 큼).
- **13시 시작의 불리함은 근무 5~9시간대에서만** 뚜렷하고, 근무가 짧으면 거의 없습니다. '오후 시작은 항상 불리'는 성립하지 않습니다.
""")
    st.info("이 분석이 보증하는 것은 *가정이 달라져도 결론의 방향이 유지되는가*까지입니다. 가정 자체가 실제와 맞는지(외부 타당성)는 실측 배송 데이터가 없어 검증하지 못했습니다.")
    with st.expander("조합별 상세 결과 (히트맵·근무시간 구간표)"):
        k = st.radio("구 수 K", sorted(g["K"].unique()), horizontal=True, index=2, key="sens_k")
        metric = st.selectbox("지표", ["순서절감", "s6", "s13", "근무h"], key="sens_metric",
                              format_func=lambda x: {"순서절감": "교통 반영 순서 최적화 절감(%, 거리 최소 순서 대비)", "s6": "6시 시작 효과(%, 음수=이득)",
                                                     "s13": "13시 시작 효과(%, 양수=손해)", "근무h": "총 근무시간(시간)"}[x])
        gk = g[g["K"] == k]
        pv = gk.pivot(index="N", columns="s", values=metric)
        ok = gk.pivot(index="N", columns="s", values="실현")
        txt = pv.round(1).astype(str).where(ok, pv.round(1).astype(str) + " ✕")
        scale = "RdBu_r" if metric in ("s6", "s13") else "YlOrRd"
        h = px.imshow(pv.values, x=[f"{c}분" for c in pv.columns], y=[f"{i}건" for i in pv.index], color_continuous_scale=scale,
                      aspect="auto", height=380, labels=dict(x="건당 정차", y="하루 건수", color=""))
        h.update_traces(text=txt.values, texttemplate="%{text}")
        h.update_layout(title="✕ = 근무 10시간 초과(비현실적 조합)")
        st.plotly_chart(h, width="stretch")
        byd = g.assign(구간=pd.cut(g["근무h"], [0, 5, 7, 9, 10, 40], labels=["≤5h", "5~7h", "7~9h", "9~10h", ">10h"]))
        t = byd.groupby("구간", observed=True).agg(조합수=("s6", "size"), 순서절감=("순서절감", "mean"), s6=("s6", "mean"), s13=("s13", "mean")).round(2)
        t.columns = ["조합 수", "교통 반영 순서 최적화 절감(%)", "6시 시작(%)", "13시 시작(%)"]
        st.dataframe(t, width="stretch")


# ----------------------------------------------------------------- 7. 데이터·방법·한계
else:
    st.title("7. 데이터 · 방법 · 한계")
    st.subheader("데이터")
    st.dataframe(pd.DataFrame([
        ["서울시 도로별 일자별 통행속도(링크 5천여 개)", "TOPIS 자료실", "2023-01~12, 2024-10", "일자·링크·시간대별 속도(km/h), 링크 길이, 도로유형, 구"],
        ["서울 생활물류 일별 택배 물량", "서울 열린데이터광장 OA-21865(분석에 사용), OA-21867(검증용)", "2018~2023(1회성 데이터)", "일자·출발/도착·품목 11종 물량(사이트 안내상 3건 이하는 NULL 처리, 내려받은 파일에는 NaN 없음). OA-21865가 서울발을 이미 포함하므로 두 파일을 더하면 중복"],
        ["서울 자치구 경계 GeoJSON", "southkorea/seoul-maps(통계청 2013)", "2013 기준", "면적·중심점·인접 관계 계산"],
        ["구 중심점 간 도로 거리", "OSRM 공개 서버", "—", "25×25 도로 거리(km), 평균 우회계수 1.30"],
        ["CJ택배 운행량 샘플(초기 프로젝트)", "서울 빅데이터 캠퍼스 샘플", "2020~2021 혼재, 25행", "참고용(컬럼 정의 불명확, 분석에서 사용 안 함)"],
    ], columns=["데이터", "출처", "기간", "내용"]), hide_index=True, width="stretch")
    st.subheader("핵심 지표")
    st.markdown("""
- **cost(분/10km)** = 600 × Σ(링크길이/속도) ÷ Σ링크길이 — 링크 길이로 가중한 조화평균 기반. 구 평균을 산술평균으로 내면 짧은 링크가 과대 반영되어 구 간 비교가 왜곡됩니다.
- **업무시간 격차(%)** = 업무시간(컬럼 라벨 09~18시) 중 최대 cost ÷ 최소 cost − 1.
- 평일 = 월~금 중 공휴일·임시공휴일·대체공휴일 제외. 도시고속도로 제외(배송 차량 이용 도로가 아니고 구 평균을 끌어올림).
""")
    st.subheader("시뮬레이션 모델")
    st.markdown("""
기사 1명이 인접한 구 K개를 하루에 한 번씩 순회. 하루 총 건수 N을 구별 물량 비중으로 배분, 구 내 주행거리는 면적과 건수로부터
**0.7124·√(건수×면적)×1.3**(무작위 점 순회 근사 × 우회계수), 구 내 정차 시간은 건수×s분, 구 간 이동은 OSRM 도로 거리와 두 구 비용의 평균.
""")
    st.subheader("한계")
    st.markdown("""
1. **정차·하차 시간, 실제 배송지, 허브 구조가 데이터에 없습니다.** 건수·정차 시간·순회 구조는 가정이며 격자 민감도로만 점검했습니다. 시뮬레이션은 구현 테스트(시뮬레이터 21개, 날짜별 예측 연결 3개)만 통과했고 **실측 데이터로 검증되지 않았습니다.**
2. 컬럼 `HH시`는 (HH−1)~HH시 구간으로 해석했습니다(`00시` 없음, 오전·저녁 증가 패턴으로 추정한 뒤 작성자가 확인. 공식 문서 인용은 없음).
3. 택배 물량은 일 단위·구 단위라 시간대 효과를 볼 수 없고, 사이트 안내상 3건 이하 값은 NULL 처리됩니다(2023-01-22는 물량이 정확한 0인지 확인하지 못함). 2023년 이후 데이터는 공개되어 있지 않습니다.
4. 구 간 이동은 구 중심점 기준이라 구 내 위치에 따른 오차가 있습니다.
5. 2023(12개월)과 2024-10에서 재현됐지만, 다른 연도·다른 도시로의 일반화는 검증하지 않았습니다.
""")
    st.subheader("기존 수작업 인접 관계 오류 (경계 폴리곤 기준)")
    st.dataframe(read("adjacency_diff.csv"), hide_index=True, width="stretch")
