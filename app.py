from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"

APP_TITLE = "Smart Energy Theft Detection using Usage Fingerprints Domain"


@st.cache_data
def load_city(city: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    city_dir = OUTPUTS / city
    daily = pd.read_parquet(city_dir / f"daily_dashboard_{city}.parquet")
    monthly = pd.read_parquet(city_dir / f"monthly_flags_{city}.parquet")
    return daily, monthly


def _add_combined_risk(monthly: pd.DataFrame, mode: str) -> pd.DataFrame:
    m = monthly.copy()
    if mode == "Injection":
        m["risk_view"] = m["risk_inj"]
    elif mode == "Weak":
        m["risk_view"] = m["risk_weak"]
    else:
        # Simple average; robust enough for ranking.
        m["risk_view"] = 0.5 * m["risk_inj"] + 0.5 * m["risk_weak"]
    return m


def _fmt_metric(x) -> str:
    try:
        if x is None:
            return "—"
        if isinstance(x, str):
            return x
        if pd.isna(x):
            return "—"
        return f"{float(x):.3f}"
    except Exception:
        return "—"


def _gauge(title: str, value) -> go.Figure:
    v = None
    try:
        if value is None or pd.isna(value):
            v = 0.0
        else:
            v = float(value)
    except Exception:
        v = 0.0

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=v,
            number={"valueformat": ".3f"},
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": "#2E86DE"},
                "steps": [
                    {"range": [0, 0.6], "color": "#F5B7B1"},
                    {"range": [0.6, 0.8], "color": "#F9E79F"},
                    {"range": [0.8, 1.0], "color": "#ABEBC6"},
                ],
            },
            title={"text": title},
        )
    )
    fig.update_layout(height=180, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def page_monthly_overview(monthly: pd.DataFrame, city: str) -> None:
    st.subheader(f"Monthly Overview ({city})")
    months = sorted(monthly["month"].unique().tolist())
    if not months:
        st.info("No months found.")
        return
    c0, c1 = st.columns([2, 1])
    with c0:
        sel_month = st.selectbox("Month", months, index=len(months) - 1)
    with c1:
        score_mode = st.selectbox("Ranking", ["Combined", "Injection", "Weak"], index=0)

    m0 = monthly.loc[monthly["month"] == sel_month].copy()
    m0 = _add_combined_risk(m0, score_mode)
    m0 = m0.sort_values("risk_view", ascending=False)

    top3 = m0.head(3).copy()
    cards = st.columns(3)
    for i, col in enumerate(cards):
        if i >= len(top3):
            break
        r = top3.iloc[i]
        with col:
            st.markdown(f"**#{i+1} {r['meter']}**")
            st.metric("Risk", f"{r['risk_view']:.3f}")
            st.caption(
                f"inj={r['risk_inj']:.3f} | weak={r['risk_weak']:.3f} | "
                f"valid_days={int(r['valid_days'])} | outage_min={float(r['outage_minutes_month']):.0f}"
            )

    st.divider()
    c2, c3 = st.columns([2, 1])
    with c2:
        # Lollipop ranking chart (cleaner than bars for ranking)
        topn = m0.head(12).iloc[::-1].copy()
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=topn["risk_view"],
                y=topn["meter"].astype(str),
                mode="markers",
                marker=dict(size=12, color="#2E86DE"),
                name="Risk",
            )
        )
        for _, r in topn.iterrows():
            fig.add_shape(
                type="line",
                x0=0,
                y0=str(r["meter"]),
                x1=float(r["risk_view"]),
                y1=str(r["meter"]),
                line=dict(color="rgba(46,134,222,0.25)", width=4),
            )
        fig.update_layout(
            title="Top meters by monthly risk",
            xaxis_title="Risk score",
            yaxis_title="Meter",
            height=420,
            margin=dict(l=10, r=10, t=60, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    with c3:
        # More relevant than a pure distribution: risk vs data quality
        fig2 = px.scatter(
            m0,
            x="outage_minutes_month",
            y="risk_view",
            hover_name="meter",
            size="valid_days",
            color="flag_union" if "flag_union" in m0.columns else None,
            title="Risk vs data quality (monthly)",
        )
        fig2.update_layout(
            xaxis_title="Outage minutes (month)",
            yaxis_title="Risk score",
            height=420,
            margin=dict(l=10, r=10, t=60, b=10),
        )
        fig2.update_yaxes(range=[0, 1])
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.markdown("**Select a meter for drilldown**")
    meter = st.selectbox("Meter", sorted(m0["meter"].astype(str).unique().tolist()))
    st.session_state["selected"] = {"city": city, "month": sel_month, "meter": meter}


def page_meter_summary(daily: pd.DataFrame, monthly: pd.DataFrame) -> None:
    st.subheader("Meter Summary (daily aggregation)")
    sel = st.session_state.get("selected")
    if not sel:
        st.info("Go to Monthly Overview and select a meter-month.")
        return
    city = sel["city"]
    month = sel["month"]
    meter = sel["meter"]

    dd = daily.loc[(daily["month"] == month) & (daily["meter"].astype(str) == str(meter))].copy()
    if dd.empty:
        st.warning("No daily rows for selection.")
        return

    dd["date_dt"] = pd.to_datetime(dd["date"].astype(str))
    dd = dd.sort_values("date_dt")

    # Month-level facts panel
    mm = monthly.loc[(monthly["month"] == month) & (monthly["meter"].astype(str) == str(meter))].copy()
    if not mm.empty:
        r = mm.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Monthly risk (inj)", f"{float(r['risk_inj']):.3f}")
        c2.metric("Monthly risk (weak)", f"{float(r['risk_weak']):.3f}")
        c3.metric("Valid days", f"{int(r['valid_days'])}")
        c4.metric("Outage minutes", f"{float(r.get('outage_minutes_month', 0.0)):.0f}")

    cA, cB = st.columns([2, 1])
    with cA:
        # Combined view: kWh (primary) + combined risk (secondary)
        risk_combined = 0.5 * dd["daily_score_inj"] + 0.5 * dd["daily_score_weak"]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Bar(x=dd["date_dt"], y=dd["kwh_day"], name="Daily kWh", marker_color="rgba(46,134,222,0.35)"),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=dd["date_dt"], y=risk_combined, name="Combined daily risk", line=dict(color="#C0392B", width=3)),
            secondary_y=True,
        )
        fig.update_layout(
            title=f"{city} {meter} {month}: daily usage vs risk",
            height=380,
            margin=dict(l=10, r=10, t=60, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        fig.update_yaxes(title_text="kWh/day", secondary_y=False)
        fig.update_yaxes(title_text="Risk (0–1)", secondary_y=True, range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
    with cB:
        figv = px.area(
            dd,
            x="date_dt",
            y="valid_fraction",
            title="Daily data validity",
        )
        figv.update_yaxes(range=[0, 1])
        st.plotly_chart(figv, use_container_width=True)

    fig2 = px.line(
        dd,
        x="date_dt",
        y=["daily_score_inj", "daily_score_weak"],
        title="Daily risk scores (Injection vs Weak)",
    )
    fig2.update_yaxes(range=[0, 1])
    st.plotly_chart(fig2, use_container_width=True)

    # Keep one behavioral indicator (optional, but lightweight)
    fig3 = px.line(dd, x="date_dt", y="evening_ratio", title="Evening ratio (18–23 / total)")
    st.plotly_chart(fig3, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption(
        "Monthly top-3 risk ranking per city; evaluation is on injected labels and weak supervision (meters-only split)."
    )

    city = st.sidebar.selectbox("City", ["MH", "BR"])
    daily, monthly = load_city(city)

    page = st.sidebar.radio("Page", ["Monthly Overview", "Meter Summary"])
    if page == "Monthly Overview":
        page_monthly_overview(monthly, city)
    else:
        page_meter_summary(daily, monthly)


if __name__ == "__main__":
    main()

