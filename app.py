"""InsureIQ | Run with streamlit run app.py."""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
REGIONS = ["northeast", "northwest", "southeast", "southwest"]
COLORS = {"No": "#098783", "Yes": "#E27143"}
st.set_page_config(page_title="InsureIQ", page_icon="📊", layout="wide")


@st.cache_data
def records():
    return pd.read_csv(ROOT / "data" / "insurance 3.csv").drop_duplicates()


@st.cache_resource
def pipeline():
    return joblib.load(ROOT / "models" / "insurance_model.joblib")


def plot(fig):
    fig.update_layout(height=340, margin=dict(t=10, b=10, l=10, r=10),
                      legend=dict(orientation="h", y=1.03, yanchor="bottom"))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def profile_bmi():
    mode = st.radio("BMI input", ["cm / kg", "ft / lb", "Enter BMI"], horizontal=True)
    if mode == "Enter BMI":
        return st.number_input("Body mass index (BMI)", 0.01, value=27.50, step=0.1)
    if mode == "cm / kg":
        a, b = st.columns(2)
        height = a.number_input("Height (cm)", 1.0, value=170.0, step=1.0, format="%.1f") / 100
        weight = b.number_input("Weight (kg)", 0.1, value=79.5, step=0.5, format="%.1f")
    else:
        a, b, c = st.columns(3)
        feet = a.number_input("Height (ft)", 0, value=5)
        inches = b.number_input("Inches", 0.0, 11.9, 7.0, 0.1, format="%.1f")
        height = (12 * feet + inches) * 0.0254
        weight = c.number_input("Weight (lb)", 0.1, value=175.0, step=1.0, format="%.1f") * 0.45359237
    if not height:
        return None
    return round(weight / height**2, 2)


def estimator():
    st.title("Estimate medical charges")
    st.write("Enter your height and weight or use a known BMI. Your estimate updates automatically.")
    left, right = st.columns([2, 3], gap="large")
    data = records()
    with left.container(border=True):
        st.subheader("Your profile")
        age = st.slider("Age", 18, 64, 35)
        bmi = profile_bmi()
        a, b = st.columns(2)
        sex = a.selectbox("Sex", ["female", "male"], format_func=str.title)
        kids = b.selectbox("Children", range(6))
        region = st.selectbox("Region", REGIONS, format_func=str.title)
        smoker = st.radio("Smoker", ["No", "Yes"], horizontal=True)
    with right.container(border=True):
        if bmi is None:
            st.warning("Enter a height greater than zero.")
            return
        low, high = data.bmi.min(), data.bmi.max()
        if not low <= bmi <= high:
            st.metric("Body mass index", f"{bmi:.2f}")
            st.warning(f"The dataset covers BMI values from {low:.2f} to {high:.2f}. "
                       "Check your measurements and units. Estimates outside this range are unavailable.")
            return
        # The saved pipeline creates age_squared and bmi_smoker internally.
        frame = pd.DataFrame(dict(age=age, sex=sex, bmi=[bmi, *range(16, 54)],
                                  children=kids, smoker=int(smoker == "Yes"), region=region))
        frame["Estimate"] = pipeline().predict(frame)
        cost = frame.Estimate.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Estimated charges", f"${cost:,.0f}" if cost >= 0 else "Unavailable")
        b.metric("Your BMI", f"{bmi:.2f}")
        c.metric("Dataset median", f"${data.charges.median():,.0f}")
        if cost < 0:
            st.warning("The model returned a negative value. It cannot reliably estimate this profile.")
        st.divider()
        st.subheader("How BMI affects the estimate")
        curve = frame[frame.Estimate >= 0].sort_values("bmi")
        fig = px.line(curve, x="bmi", y="Estimate", labels={"bmi": "BMI"},
                      color_discrete_sequence=["#098783"])
        if cost >= 0:
            fig.add_scatter(x=[bmi], y=[cost], mode="markers", name="Your profile",
                            marker=dict(size=13, color="#E27143"), showlegend=False)
        fig.update_traces(hovertemplate="BMI %{x:.2f}<br>$%{y:,.0f}<extra></extra>")
        plot(fig)
        st.caption("Only BMI varies along the line. Negative predictions are omitted.")
    st.info("This regression estimates recorded medical charges in USD. It cannot determine your premium or out-of-pocket costs.")
    with st.expander("How the model works"):
        st.write("The notebook fits linear regression with age squared and a BMI × smoking interaction. "
                 "Sex and region are one-hot encoded. The saved model uses smoking only through its interaction with BMI. "
                 "Individual charges can differ substantially from the estimate.")


def explorer():
    st.title("Explore medical charges")
    st.write("Compare recorded charges by age, BMI and region. Each dot represents one record.")
    data = records()
    with st.container(border=True):
        a, b, c = st.columns([2, 1, 1])
        regions = a.multiselect("Regions", REGIONS, default=REGIONS, format_func=str.title)
        ages = b.slider("Age range", 18, 64, (18, 64))
        smoking = c.selectbox("Smoker", ["All", "No", "Yes"])
    subset = data[data.region.isin(regions) & data.age.between(*ages)].copy()
    if smoking != "All":
        subset = subset[subset.smoker == smoking.lower()]
    if subset.empty:
        st.warning("No matching records. Select at least one region or broaden the filters.")
        return
    a, b, c = st.columns(3)
    a.metric("Matching records", f"{len(subset):,} / {len(data):,}", border=True)
    b.metric("Median charges", f"${subset.charges.median():,.0f}", border=True)
    c.metric("Mean charges", f"${subset.charges.mean():,.0f}", border=True)
    subset["Smoker"] = subset.smoker.str.title()
    subset["Region"] = subset.region.str.title()
    left, right = st.columns([3, 2])
    with left.container(border=True):
        axis = st.radio("Charges by", ["Age", "BMI"], horizontal=True)
        plot(px.scatter(subset, x=axis.lower(), y="charges", color="Smoker",
                        color_discrete_map=COLORS, opacity=0.65, hover_data=["Region"],
                        labels={axis.lower(): axis, "charges": "Charges"}))
    with right.container(border=True):
        st.subheader("Regional medians")
        summary = subset.groupby("Region", as_index=False).charges.median()
        plot(px.bar(summary, x="Region", y="charges", labels={"charges": "Median charges"},
                    color_discrete_sequence=["#098783"]))
    st.caption("Filters apply to both charts. Differences between groups do not establish causation.")
    with st.expander("View matching records"):
        st.dataframe(subset[data.columns], hide_index=True)


st.sidebar.title("InsureIQ")
page = st.navigation([st.Page(estimator, title="Cost estimator", icon=":material/calculate:"),
                      st.Page(explorer, title="Data explorer", icon=":material/analytics:")])
st.sidebar.caption("Insurance analysis  /  USD")
page.run()
