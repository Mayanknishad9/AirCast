"""AirCast dashboard.   streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aircast import config as C
from aircast.predict import get_forecaster

BAND_COLORS = {"Good": "#1baf7a", "Satisfactory": "#7cc36a", "Moderate": "#eda100",
               "Poor": "#eb6834", "Very Poor": "#e34948", "Severe": "#8b1a1a"}

st.set_page_config(page_title="AirCast", page_icon="🌫️", layout="wide")
st.title("AirCast — 72-hour PM2.5 forecasts")
st.caption("Deep-learning air-quality forecaster trained on CPCB hourly data for 7 Indian cities (2015–2020). "
           "Pick a city and a moment in the held-out test year; the model only sees the 7 days before it.")


@st.cache_resource
def forecaster():
    return get_forecaster()


try:
    f = forecaster()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
c1, c2, c3 = st.columns([1, 1, 1])
city = c1.selectbox("City", f.cities, index=0)
lo, hi = f.origin_range(city)
test_lo = max(pd.Timestamp(C.VAL_END), lo)
day = c2.date_input("Forecast from (date)", value=pd.Timestamp("2019-10-25").date(),
                    min_value=test_lo.date(), max_value=(hi - pd.Timedelta(hours=72)).date())
hour = c3.slider("Hour", 0, 23, 0)
origin = pd.Timestamp(day) + pd.Timedelta(hours=hour)

try:
    res = f.forecast_city(city, origin)
except ValueError as e:
    st.error(str(e))
    st.stop()

cols = st.columns(3)
for col, d in zip(cols, res["daily_mean"]):
    when = (origin + pd.Timedelta(days=d["day"] - 1)).strftime("%d %b")
    col.metric(f"Day {d['day']} ({when}) mean", f"{d['pm25']:.0f} µg/m³", d["aqi_band"], delta_color="off")

hist = pd.DataFrame(res["history"]).assign(kind="Last 7 days (actual)")
fc = pd.DataFrame(res["forecast"])
plot = pd.concat([
    hist.rename(columns={"pm25": "value"})[["time", "value", "kind"]],
    fc.rename(columns={"pm25": "value"})[["time", "value"]].assign(kind=f"Forecast ({res['model']})"),
    fc.rename(columns={"actual": "value"})[["time", "value"]].assign(kind="What actually happened"),
])
plot["time"] = pd.to_datetime(plot["time"])
chart = alt.Chart(plot.dropna()).mark_line(strokeWidth=2).encode(
    x=alt.X("time:T", title=None),
    y=alt.Y("value:Q", title="PM2.5 (µg/m³)"),
    color=alt.Color("kind:N", title=None, scale=alt.Scale(
        domain=["Last 7 days (actual)", f"Forecast ({res['model']})", "What actually happened"],
        range=["#52514e", "#1baf7a", "#2a78d6"]), legend=alt.Legend(orient="top")),
    tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("value:Q", format=".0f"), "kind:N"],
).properties(height=380)
rule = alt.Chart(pd.DataFrame({"t": [origin]})).mark_rule(strokeDash=[4, 4], color="#9a9893").encode(x="t:T")
st.altair_chart(chart + rule, width="stretch")

fc_ok = fc.dropna(subset=["actual"])
if len(fc_ok):
    err = (fc_ok["pm25"] - fc_ok["actual"]).abs().mean()
    st.caption(f"Mean absolute error over this 72-hour window: **{err:.1f} µg/m³** "
               f"({len(fc_ok)} observed hours).")

results = C.REPORTS / "results.md"
if results.exists():
    with st.expander("How the models compare on the whole test year"):
        st.markdown(results.read_text(encoding="utf-8").split("\n", 2)[2])
        for fig in ["rmse_vs_horizon.png", "rmse_by_city.png"]:
            if (C.FIGURES / fig).exists():
                st.image(str(C.FIGURES / fig))
