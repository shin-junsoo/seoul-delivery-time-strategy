"""프로젝트의 핵심 분석 결과와 결론을 한 페이지에 모은 요약 화면.

app.py의 '한눈에 보기' 메뉴에서 실행된다(단독 페이지가 아님. pages/ 폴더에 두면 Streamlit이 사이드바에 별도 페이지로 표시함).

01~05는 실측 데이터(TOPIS 통행속도, 서울 생활물류 물량)에서 직접 나온 결과다.
06은 배송 순회 시뮬레이션의 미리 계산된 결과(scripts/06_simulation.py)로, 가정에 의존하므로
실측 결과와 구분해 '가정 기반 시나리오'로 표시하고 결론의 방향 위주로 보여 준다.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

P = Path(__file__).resolve().parents[1] / "data" / "processed"
MONTHS = [f"2023-{m:02d}" for m in range(1, 13)]


NAMES = ["city_metrics", "city_curve", "daytype_curve", "priority", "regression_results", "regression_gu_results",
         "cost_gu_hour", "grid_results", "repro_sim", "cluster_base"]


@st.cache_data
def _load(stamp_key):
    tables = [pd.read_csv(P / f"{name}.csv", encoding="utf-8-sig") for name in NAMES]
    with (P / "stats.json").open(encoding="utf-8") as f:
        return *tables, json.load(f)


def load():
    """캐시 키에 파일 수정 시각·크기를 넣어, 데이터 파일이 바뀌면 다시 읽는다(코드가 같아도)."""
    files = [P / f"{name}.csv" for name in NAMES] + [P / "stats.json"]
    return _load(tuple((f.stat().st_mtime_ns, f.stat().st_size) for f in files))


metrics, curve, daytype, priority, regression, reg_gu, cost_gu, grid, repro, clusters, stats = load()
WORK = list(range(9, 19))  # 컬럼 라벨 09~18시 = 08~18시 구간(업무시간)
y = metrics.set_index("period").loc["2023"]
monthly = metrics[metrics["period"].isin(MONTHS)]
city = curve[curve["period"] == "2023"]
weekend = daytype[daytype["daytype"] == "주말·휴일"]

first = priority[priority["분류"].str.startswith("1순위")].sort_values("업무격차%", ascending=False)
share = first["물량비중%"].sum()
by_gap = priority.sort_values("업무격차%", ascending=False)
top, bottom = by_gap.iloc[0], by_gap.iloc[-1]
rho = stats["gap_rank_spearman_month_vs_year"]["mean"]
rho_next = stats["gap_rank_spearman_2023_vs_2024-10"]
worst_hour = int(y["업무최고시"])
n_worst = stats["work_worst_hour_counts_2023"].get(str(worst_hour), 0)
same_peak = monthly["최고시"].nunique() == 1 and monthly["최저시"].nunique() == 1
m3 = regression[regression["모형"].str.startswith("M3")].iloc[0]
gu_sig_raw, gu_sig_holm, gu_n = int(reg_gu["유의_원p"].sum()), int((reg_gu["p_holm"] < 0.05).sum()), len(reg_gu)

# 시뮬레이션(가정 기반): 기준 시나리오 = 구 4개·하루 80건·건당 3분, 2023 평일 교통
SIM_PAGE = "6. 배송 순회 시뮬레이터"
real = grid[grid["실현"]]                      # 9시 시작 기준 근무 10시간 이하 조합
sim_base = repro.set_index("period").loc["2023"]
sim_months = repro[repro["period"].isin(MONTHS + ["2024-10"])]
top_in = clusters[clusters["취약구포함"]]
top_out = clusters[~clusters["취약구포함"]]
# 순서 비교(기준 시나리오 375개 묶음 평균). 무작위순서·최악순서 = 최적 순서보다 더 걸리는 %, 순서절감 = 거리 최소 순서 대비 %
dist_gap = 1 / (1 - clusters["순서절감"] / 100) - 1                      # 거리 최소 순서가 최적보다 더 걸리는 비율
order_by_distance = ((1 - (1 + dist_gap) / (1 + clusters["무작위순서"] / 100)) * 100).mean()  # 아무 순서 -> 거리 최소 순서


def span(h):
    # 전각 물결(app.py hl 과 동일): 반각 ~ 두 개가 한 문장에 있으면 마크다운 취소선으로 렌더링됨
    return f"{h - 1:02d}～{h:02d}시"


def work_window(gu):
    """구의 2023 평일 업무시간 중 가장 빠른/느린 구간과 10km당 이동시간 차이(분)."""
    c = cost_gu[(cost_gu["period"] == "2023") & (cost_gu["gu"] == gu) & cost_gu["h"].isin(WORK)].set_index("h")["cost"]
    fast, slow = int(c.idxmin()), int(c.idxmax())
    return dict(구=gu, 빠른=f"{span(fast)} ({c[fast]:.1f}분)", 느린=f"{span(slow)} ({c[slow]:.1f}분)",
                차이=f"+{c[slow] - c[fast]:.1f}분", 격차=f"{(c[slow] / c[fast] - 1) * 100:.0f}%")


guide = pd.DataFrame([work_window(g) for g in first["gu"]])
guide.columns = ["구", "가장 빠른 업무시간 구간 (10km당 이동시간)", "가장 느린 구간 (10km당 이동시간)", "10km당 차이", "격차"]


def goto(page_name):
    st.session_state["page"] = page_name


st.markdown("""
<style>
/* 배경·글자색은 Streamlit 기본 테마를 따르고, 카드는 반투명 회색 + 테두리만 사용(라이트/다크 모두 대응) */
.kpi, .concl {border:1px solid rgba(128,128,128,.28);border-radius:8px;padding:14px 18px;}
.kpi {height:190px;box-sizing:border-box;display:grid;grid-template-rows:38px 52px 1fr;gap:8px;}
.kpi-label {font-size:13px;line-height:19px;opacity:.7;}
.kpi-value {font-size:clamp(18px,1.7vw,28px);font-weight:600;line-height:1.2;align-self:center;white-space:nowrap;letter-spacing:-.5px;}
.kpi-note {font-size:12px;line-height:18px;opacity:.65;overflow-wrap:anywhere;}
.card-title {font-size:17px;font-weight:700;margin-bottom:4px;}
.card-note {font-size:12px;opacity:.65;}
[class*="st-key-overview_chart_"] .card-title {min-height:26px;}
[class*="st-key-overview_chart_"] .card-note {min-height:36px;}
.decision {background:rgba(128,128,128,.12);border-radius:8px;padding:13px 15px;font-size:14px;line-height:1.8;}
.district {display:inline-block;border:1px solid #c0392b;color:#c0392b;border-radius:20px;padding:2px 11px;margin:4px 3px 0 0;font-weight:600;}
.concl {height:310px;box-sizing:border-box;display:grid;grid-template-rows:22px 58px minmax(0,1fr);gap:8px;font-size:13.5px;line-height:1.65;}
.concl b.num {display:block;color:#c0392b;font-size:12px;letter-spacing:1px;margin-bottom:2px;}
.concl b.head {display:block;font-size:15.5px;line-height:1.6;margin:0;overflow:auto;}
.concl-body {min-height:0;overflow-y:auto;overflow-wrap:anywhere;}
.concl.neg {background:rgba(128,128,128,.10);}
.concl-sim {border:2px dashed rgba(41,128,185,.55);border-radius:8px;padding:14px 18px;font-size:13.5px;line-height:1.65;margin-top:12px;}
.concl-sim b.num {color:#2980b9;font-size:12px;letter-spacing:1px;}
.concl-sim b.head {display:block;font-size:15.5px;line-height:1.6;margin:2px 0 4px;}
.limit {font-size:12.5px;opacity:.7;line-height:1.7;}
/* 06: 가정 기반 시나리오는 점선 테두리 + 배지로 실측 결과와 구분 */
.st-key-overview_sim {border:2px dashed rgba(41,128,185,.55) !important;}
.scenario-tag {display:inline-block;background:rgba(41,128,185,.14);color:#2980b9;border:1px solid rgba(41,128,185,.5);
  border-radius:20px;padding:1px 10px;font-size:12px;font-weight:700;margin-left:8px;vertical-align:middle;}
.sim-note {background:rgba(41,128,185,.08);border-left:4px solid #2980b9;border-radius:6px;padding:11px 14px;font-size:13.5px;line-height:1.75;}
.cta-lead {text-align:center;font-size:15px;font-weight:600;margin:6px 0 4px;}
/* 시뮬레이터 이동 버튼: 크게, 눈에 띄게 */
@keyframes cta-pulse {0% {box-shadow:0 0 0 0 rgba(192,57,43,.55);} 70% {box-shadow:0 0 0 14px rgba(192,57,43,0);} 100% {box-shadow:0 0 0 0 rgba(192,57,43,0);}}
.st-key-sim_cta button {min-height:62px;border-radius:12px;border:none;background:linear-gradient(90deg,#c0392b,#e74c3c);
  animation:cta-pulse 2s infinite;transition:transform .15s;}
.st-key-sim_cta button:hover {transform:translateY(-2px);background:linear-gradient(90deg,#a93226,#c0392b);}
.st-key-sim_cta button p {font-size:19px;font-weight:800;color:#fff;letter-spacing:.3px;}
</style>
""", unsafe_allow_html=True)

st.title("배송 시간대 전략, 언제 피하고 어디부터 볼까?")
st.markdown("서울시 도로별 통행속도(링크 5천여 개, 2023년 12개월)와 생활물류 택배 물량(365일)을 결합한 분석입니다. 평일 기준 · 도시고속도로 제외")

# ---------------------------------------------------------------- KPI
cards = [
    ("하루 중 10km당 이동시간", f"{y['최저']:.1f} → {y['최고']:.1f}", f"분/10km · 서울 전체 · 최저 대비 +{y['전일격차']:.0f}%"),
    ("업무시간 내 시간대 격차", f"{y['업무격차']:.0f}%", f"{span(worst_hour)}가 가장 느림 · 25개 구 중 {n_worst}개 동일"),
    ("구별 격차 범위", f"{bottom['업무격차%']:.0f}% ~ {top['업무격차%']:.0f}%", f"{bottom['gu']} ~ {top['gu']}"),
    ("구별 격차 순위 재현성", f"ρ = {rho:.2f}", f"월↔연간 12개월 평균 · 2024-10과 ρ = {rho_next:.2f}"),
    ("우선 검토 지역", f"{len(first)}개 구", f"격차·물량 모두 큼 · 서울 도착 물량의 {share:.1f}%"),
]
for col, (label, value, note) in zip(st.columns(5), cards):
    col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
                 f'<div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)

st.write("")


def chart_style(fig, height, legend=False):
    fig.update_layout(height=height, margin=dict(l=8, r=12, t=12, b=8), showlegend=legend)
    if legend:
        fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    return fig


PLOT = {"displayModeBar": False}

# ---------------------------------------------------------------- 1행: 언제 · 어느 구
left, right = st.columns(2)
with left:
    with st.container(border=True, height=540, key="overview_chart_time"):
        st.markdown('<div class="card-title">01 · 언제 느린가</div>'
                    '<div class="card-note">서울 전체 시간대별 10km당 이동시간(분) · 평일 vs 주말·휴일</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_scatter(x=city["h"] - 0.5, y=city["cost"], mode="lines", name="평일",
                        line=dict(color="#c0392b", width=3), fill="tozeroy", fillcolor="rgba(192,57,43,.10)",
                        hovertemplate="구간 중앙 시각 %{x}시<br>%{y:.1f}분/10km<extra>평일</extra>")
        fig.add_scatter(x=weekend["h"] - 0.5, y=weekend["cost"], mode="lines", name="주말·휴일",
                        line=dict(color="#7f8c8d", width=2, dash="dot"),
                        hovertemplate="구간 중앙 시각 %{x}시<br>%{y:.1f}분/10km<extra>주말·휴일</extra>")
        fig.update_xaxes(title=None, tickvals=[0.5, 6.5, 12.5, 18.5, 23.5],
                         ticktext=["00~01시", "06~07시", "12~13시", "18~19시", "23~24시"])
        fig.update_yaxes(title="분/10km")
        st.plotly_chart(chart_style(fig, 290, legend=True), width="stretch", config=PLOT)
        peak_note = "12개월 모두 같은 시각에 최저·최고" if same_peak else "월별로 최저·최고 시각이 일부 다름"
        st.caption(f"최저 {span(int(y['최저시']))} · 최고 {span(int(y['최고시']))} ({peak_note}). "
                   f"업무시간 안에서는 13시 전후가 가장 빠르고({y['cost13']:.1f}분) {span(worst_hour)}가 가장 느립니다({y['cost18']:.1f}분). "
                   "평일·주말 차이는 아침·저녁 피크에 집중됩니다.")

with right:
    with st.container(border=True, height=540, key="overview_chart_district"):
        st.markdown('<div class="card-title">02 · 어느 구가 시간대 영향을 크게 받나</div>'
                    '<div class="card-note">구별 업무시간 내 시간대 격차(%) = 최대 / 최소 − 1 · 빨간색은 우선 검토 구</div>', unsafe_allow_html=True)
        is_first = by_gap["분류"].str.startswith("1순위")
        fig = go.Figure(go.Bar(x=by_gap["gu"].str.replace("구$", "", regex=True), y=by_gap["업무격차%"],
                               marker_color=["#c0392b" if v else "#95a5a6" for v in is_first],
                               hovertemplate="%{x}구<br>격차 %{y:.1f}%<extra></extra>"))
        fig.add_hline(y=y["업무격차"], line_dash="dot", line_color="gray",
                      annotation_text=f"서울 전체 {y['업무격차']:.0f}%", annotation_position="top right")
        fig.update_xaxes(tickangle=-60, tickfont=dict(size=10))
        fig.update_yaxes(title="격차(%)")
        st.plotly_chart(chart_style(fig, 290), width="stretch", config=PLOT)
        st.caption(f"{top['gu']} {top['업무격차%']:.0f}% · {by_gap.iloc[1]['gu']} {by_gap.iloc[1]['업무격차%']:.0f}% 등 상위 구와 "
                   f"{bottom['gu']} {bottom['업무격차%']:.0f}% 등 하위 구의 차이가 4배 이상입니다. 이 순위는 월별·연도별로 재현됩니다. "
                   f"격차 {top['업무격차%']:.0f}%는 가장 느린 시간대가 가장 빠른 시간대보다 {top['업무격차%']:.0f}% 오래 걸린다는 뜻이며, "
                   f"{top['업무격차%']:.0f}% 절감을 의미하지 않습니다.")

st.write("")

# ---------------------------------------------------------------- 2행: 우선 검토 · 물량 가설
left, right = st.columns(2)
with left:
    with st.container(border=True, height=540, key="overview_chart_priority"):
        st.markdown('<div class="card-title">03 · 어디부터 검토할까</div>'
                    '<div class="card-note">오른쪽 위: 시간대 격차와 배송 수요가 모두 큰 지역</div>', unsafe_allow_html=True)
        is_first = priority["분류"].str.startswith("1순위")
        fig = go.Figure()
        for flag, color in ((False, "#95a5a6"), (True, "#c0392b")):
            d = priority[is_first == flag]
            fig.add_scatter(x=d["업무격차%"], y=d["물량비중%"], mode="markers+text" if flag else "markers",
                            text=d["gu"].str.replace("구$", "", regex=True) if flag else None, textposition="top center",
                            textfont=dict(size=10), customdata=d["gu"],
                            marker=dict(size=11, color=color),
                            hovertemplate="%{customdata}<br>격차 %{x:.1f}% · 물량 %{y:.1f}%<extra></extra>")
        fig.add_vline(x=priority["업무격차%"].median(), line_dash="dot", line_color="gray")
        fig.add_hline(y=priority["물량비중%"].median(), line_dash="dot", line_color="gray")
        fig.update_xaxes(title="업무시간 주행시간 격차(%)")
        fig.update_yaxes(title="서울 도착 물량 비중(%)")
        st.plotly_chart(chart_style(fig, 290), width="stretch", config=PLOT)
        tags = "".join(f'<span class="district">{g}</span>' for g in first["gu"])
        st.markdown(f'<div class="decision"><b>우선 검토 구</b> · 점선은 25개 구 중앙값, 두 지표가 모두 중앙값 이상인 구<br>{tags}</div>',
                    unsafe_allow_html=True)

with right:
    with st.container(border=True, height=540, key="overview_chart_regression"):
        st.markdown('<div class="card-title">04 · 물량이 많은 날 더 막힐까</div>'
                    '<div class="card-note">하루 물량이 10만 건 늘어날 때의 10km당 이동시간 변화(분) · 95% 신뢰구간(HAC)</div>', unsafe_allow_html=True)
        names = {"M1": "물량만", "M2": "+ 요일·월", "M3": "+ 공휴일·연휴 전후 (주 모형)", "S1": "M3, 평일만"}
        rows = regression[regression["모형"].str[:2].isin(names)].copy()
        rows["label"] = rows["모형"].str[:2].map(names)
        rows = rows.iloc[::-1]
        fig = go.Figure(go.Scatter(
            x=rows["계수_분per10만건"], y=rows["label"], mode="markers",
            marker=dict(size=10, color=["#c0392b" if m.startswith("M3") else "#7f8c8d" for m in rows["모형"]]),
            error_x=dict(type="data", symmetric=False, color="#bdc3c7",
                         array=rows["CI상한"] - rows["계수_분per10만건"], arrayminus=rows["계수_분per10만건"] - rows["CI하한"]),
            hovertemplate="%{y}<br>%{x:+.2f}분<extra></extra>"))
        fig.add_vline(x=0, line_dash="dot", line_color="gray")
        fig.update_xaxes(title="10km당 이동시간 변화(분) · 물량 10만 건 증가 시")
        st.plotly_chart(chart_style(fig, 290), width="stretch", config=PLOT)
        st.markdown(
            f'<div class="decision">날짜 특성(요일·월·공휴일·연휴 전후)을 통제하면 계수는 <b>{m3["계수_분per10만건"]:+.2f}분</b>, '
            f'95% CI {m3["CI하한"]:+.2f}~{m3["CI상한"]:+.2f}로 <b>0을 포함</b>합니다. '
            f'휴일을 통제하지 않으면 +0.16분으로 보이지만, 공휴일에 물량이 적고 도로도 한산해서 생기는 착시입니다. '
            f'구별로 따로 봐도 {gu_n}개 구 중 다중검정 보정 후 유의한 구는 {gu_sig_holm}개입니다.</div>', unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------- 우선 검토 구의 시간대 안내
with st.container(border=True):
    st.markdown('<div class="card-title">05 · 우선 검토 구에서는 어느 시간대를 볼까</div>'
                '<div class="card-note">2023 평일 업무시간(08~18시) 안에서 구별 10km당 이동시간이 가장 짧은 구간과 가장 긴 구간</div>',
                unsafe_allow_html=True)
    st.dataframe(guide, hide_index=True, width="stretch")
    st.caption("표의 값은 관측된 대표 주행시간의 차이이며 실제 배송 절감시간이 아닙니다. 구 전체 도로의 거리 가중 평균이라 구 안의 개별 경로와 다를 수 있습니다.")
    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("구별 시간대 확인 →", on_click=goto, args=("1. 시간대·구별 지체",), width="stretch")
    b2.button("우선 검토 기준 확인 →", on_click=goto, args=("5. 우선 대응 구",), width="stretch")

st.write("")

# ---------------------------------------------------------------- 06: 시뮬레이션 (가정 기반 시나리오)
with st.container(border=True, key="overview_sim"):
    st.markdown('<div class="card-title">06 · 그래서 몇 시에 출발할까<span class="scenario-tag">가정 기반 시나리오</span></div>'
                '<div class="card-note">위 실측 속도로 배송 순회를 시뮬레이션한 결과 · 하루 건수·건당 정차시간·순회 구 수는 실측이 없어 가정</div>',
                unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**출발 시각별 하루 주행시간 (9시 출발 대비 %)**")
        starts = ["06시 출발", "09시 출발 (기준)", "13시 출발"]
        vals = [sim_base["s6"], 0.0, sim_base["s13"]]
        lo = [real["s6"].min(), 0.0, real["s13"].min()]
        hi = [real["s6"].max(), 0.0, real["s13"].max()]
        fig = go.Figure(go.Bar(
            x=starts, y=vals, marker_color=["#27ae60", "#95a5a6", "#c0392b"],
            text=[f"{v:+.1f}%" if i != 1 else "기준" for i, v in enumerate(vals)], textposition="outside",
            error_y=dict(type="data", symmetric=False, color="#7f8c8d", thickness=1.5,
                         array=[h - v for h, v in zip(hi, vals)], arrayminus=[v - l for l, v in zip(lo, vals)]),
            hovertemplate="%{x}<br>기준 시나리오 %{y:+.1f}%<extra></extra>"))
        fig.add_hline(y=0, line_color="gray", line_width=1)
        fig.update_yaxes(title="변화(%) · 음수=단축")
        st.plotly_chart(chart_style(fig, 290), width="stretch", config=PLOT)
        st.caption(f"막대: 기준 시나리오(구 4개·하루 80건·건당 3분). 세로선: 현실적 가정 {len(real)}개 조합의 범위 "
                   f"(6시 {real['s6'].min():+.0f}~{real['s6'].max():+.0f}%, 13시 {real['s13'].min():+.0f}~{real['s13'].max():+.0f}%).")
    with right:
        st.markdown("**무엇이 더 효과적인가 (하루 주행시간 단축 %, 기준 시나리오)**")
        steps = ["① 순서를 거리 기준으로 정하기<br>(아무 순서 대비)", "② 교통 반영 순서 최적화<br>(①에 추가)", "③ 출발을 9시→6시로<br>(②에 추가)"]
        effects = [order_by_distance, clusters["순서절감"].mean(), -clusters["s6"].mean()]
        fig = go.Figure(go.Bar(
            y=steps[::-1], x=effects[::-1], orientation="h", marker_color=["#27ae60", "#95a5a6", "#2980b9"],
            text=[f"{v:.1f}%" for v in effects[::-1]], textposition="outside",
            hovertemplate="%{y}<br>평균 %{x:.1f}% 단축<extra></extra>"))
        fig.update_xaxes(title="단축 효과(%)", range=[0, max(effects) * 1.3])
        st.plotly_chart(chart_style(fig, 210), width="stretch", config=PLOT)
        st.caption(f"인접한 구 4개 묶음 {len(clusters)}개 평균. 순서는 중요하지만(아무 순서는 최적보다 평균 "
                   f"{clusters['무작위순서'].mean():.1f}%, 최악 순서는 {clusters['최악순서'].mean():.1f}% 더 걸림) "
                   "거리 기준으로 정하면 그 이득을 거의 다 얻습니다.")
        st.markdown(
            f'<div class="decision">인접한 구 4개 묶음 {len(clusters)}개를 모두 돌려 보면 <b>6시 출발은 {len(clusters)}개 전부에서 단축</b>됐습니다. '
            f'시간대 격차 상위 5개 구가 포함된 묶음은 평균 <b>{top_in["s6"].mean():.1f}%</b>, '
            f'포함되지 않은 묶음은 {top_out["s6"].mean():.1f}%로, <b>시간대 영향이 큰 구를 맡을수록 일찍 출발하는 효과가 큽니다.</b></div>',
            unsafe_allow_html=True)
    st.markdown(
        f'<div class="sim-note"><b>결론의 방향은 가정을 바꿔도 유지됩니다.</b> 하루 건수·정차시간·구 수를 {len(grid)}개 조합으로 바꿨을 때 '
        f'현실적인 {len(real)}개 조합 전부에서 6시 출발이 9시보다 빨랐고, 교통 반영 순서 최적화(거리 기준 순서 대비)는 최대 {real["순서절감"].max():.1f}%에 그쳤습니다. '
        f'아무 순서로 도는 손해는 구 수가 많을수록 커집니다(현실적 조합 평균 {real["무작위순서"].mean():.1f}%, 범위 {real["무작위순서"].min():.1f}~{real["무작위순서"].max():.1f}%). '
        f'2023년 12개월과 2024-10 교통으로 따로 계산해도 6시 출발 효과는 {sim_months["s6"].min():.1f}~{sim_months["s6"].max():.1f}%였습니다. '
        '<br>다만 분·% 값은 가정에 따라 달라지는 <b>참고치</b>이며 실제 배송 기록으로 검증되지 않았습니다. '
        '13시 출발의 불리함은 근무시간이 5~9시간일 때만 뚜렷합니다.</div>', unsafe_allow_html=True)
    st.markdown('<div class="cta-lead">👇 숫자는 조건마다 다릅니다. 담당 구와 물량을 직접 넣어 확인해 보세요</div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    mid.button("🚚 내 조건으로 배송 시뮬레이션 해 보기 →", key="sim_cta", type="primary", width="stretch",
               on_click=goto, args=(SIM_PAGE,))

st.write("")

# ---------------------------------------------------------------- 결론
st.markdown('<div class="card-title" style="margin:4px 0 8px;">분석에서 도출한 결론</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
concl = [
    (c1, "", "01", "피크 시간대가 가장 큰 변수",
     f"평일 10km당 이동시간은 새벽 {y['최저']:.0f}분에서 저녁 {y['최고']:.0f}분으로 {y['전일격차']:.0f}% 늘어납니다. "
     f"업무시간 안에서도 {span(worst_hour)}가 가장 느려 {n_worst}개 구가 같은 결론입니다. 12개월에 걸쳐 유사한 시간대 패턴이 관측됩니다."),
    (c2, "", "02", "구마다 시간대 영향이 다르다",
     f"업무시간 내 격차는 {top['gu']} {top['업무격차%']:.0f}%, {by_gap.iloc[1]['gu']} {by_gap.iloc[1]['업무격차%']:.0f}%로 크고 "
     f"{bottom['gu']} {bottom['업무격차%']:.0f}%로 작습니다. 월별 순위 상관 평균 {rho:.2f}, 2024-10과도 {rho_next:.2f}로 순위가 재현됩니다."),
    (c3, "", "03", f"{', '.join(first['gu'].str.replace('구$', '', regex=True))}부터 검토",
     f"격차와 배송 수요가 모두 중앙값 이상인 {len(first)}개 구로, 서울 도착 물량의 {share:.1f}%를 차지합니다. "
     "피크 시간대 회피와 방문 시간 조정을 먼저 검토할 지역입니다."),
    (c4, " neg", "04", "물량 많은 날이 더 막힌다는 증거는 없음",
     f"날짜 특성을 통제한 회귀에서 물량과 소요시간의 큰 양의 연관은 확인되지 않았습니다(상한 {m3['CI상한']:+.2f}분/10만 건). "
     "물량은 혼잡의 원인이 아니라 구별 수요 가중치로만 사용했습니다."),
]
for col, cls, num, head, body in concl:
    col.markdown(f'<div class="concl{cls}"><b class="num">CONCLUSION {num}</b><b class="head">{head}</b><div class="concl-body">{body}</div></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="concl-sim"><b class="num">CONCLUSION 05</b><span class="scenario-tag">가정 기반 시나리오</span>'
    '<b class="head">순서는 거리 기준이면 충분하고, 추가 개선은 출발 시각에서</b>'
    f'구 방문 순서를 아무렇게나 정하면 최적보다 평균 {clusters["무작위순서"].mean():.1f}% 더 걸리지만, 거리가 짧게 이어지는 순서만 지켜도 그 차이는 거의 사라집니다. '
    f'교통을 반영해 순서를 더 다듬는 효과는 평균 {real["순서절감"].mean():.1f}%로 작은 반면, '
    f'6시 출발은 현실적 가정 {len(real)}개 조합 전부에서 9시 출발보다 하루 주행시간이 짧았고(평균 {real["s6"].mean():.1f}%), '
    f'시간대 격차가 큰 구를 맡을수록 효과가 컸습니다(격차 상위 구 포함 묶음 {top_in["s6"].mean():.1f}% vs 미포함 {top_out["s6"].mean():.1f}%). '
    '분·% 값은 가정에 따른 참고치이며 방향만 해석하세요(06 참고).</div>', unsafe_allow_html=True)

st.write("")
st.markdown(
    '<div class="limit"><b>해석 범위</b> · 실제 배송시간이 아닌 도로 주행시간 지표입니다. 우선 검토 분류는 중앙값 기준의 상대적 순서이며 실제 절감 효과는 검증하지 않았습니다. '
    '물량과 소요시간의 관계는 날짜 특성을 통제한 연관성이지 인과 효과가 아니고, 날씨·전체 교통량은 통제하지 못했습니다. '
    '구별 격차의 "월↔연간" 순위 비교에는 같은 월의 자료가 연간 값에 포함됩니다. '
    '2023년(12개월)과 2024-10에서 재현됐지만 다른 연도·도시로의 일반화는 검증하지 않았습니다. '
    '06번 배송 순회 시뮬레이션은 정차시간·배송지 데이터가 없어 가정에 의존하므로 결론의 방향만 해석하고 분·% 값은 참고치로 보세요.</div>', unsafe_allow_html=True)
st.sidebar.caption("실측 데이터 분석 결과(01~05)와 가정 기반 시뮬레이션 요약(06)을 모은 페이지입니다. 상세 분석은 다른 메뉴에서 확인할 수 있습니다.")
