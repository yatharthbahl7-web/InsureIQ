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
    mode = st.radio("Measurements", ["cm / kg", "ft / lb", "Enter BMI"], horizontal=True)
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
    with right:
        st.html("""
            <style>
            .st-key-estimate {
                background:
                    radial-gradient(circle at 100% 0%, #ffffff14 0 22%, transparent 22.3%),
                    radial-gradient(circle at 100% 0%, #ffffff0c 0 39%, transparent 39.3%),
                    linear-gradient(115deg, #123550, #087a74);
                border-radius: 1.25rem;
                padding: clamp(1.3rem, 4vw, 2.4rem);
            }
            .st-key-estimate p, .st-key-estimate [data-testid="stMetricValue"] {
                color: white;
            }
            .st-key-estimate [data-testid="stMetricValue"] {
                font-size: clamp(2.6rem, 5vw, 4rem);
                font-weight: 700;
                line-height: 1.15;
            }
            </style>
        """)
        if bmi is None:
            st.warning("Enter a height greater than zero to see your estimate.")
            return
        low, high = data.bmi.min(), data.bmi.max()
        if not low <= bmi <= high:
            st.metric("Your BMI", f"{bmi:.2f}")
            st.warning(f"Check your measurements and units. We can estimate charges "
                       f"for a BMI between {low:.2f} and {high:.2f}.")
            return

        profile = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": kids,
            "smoker": int(smoker == "Yes"),
            "region": region,
        }])
        cost = pipeline().predict(profile)[0]
        if cost < 0:
            st.warning("We can?t give a reliable estimate for these details.")
            return

        with st.container(key="estimate"):
            st.metric("Estimated medical charges (USD)", f"${cost:,.0f}")
            st.write(f"Age {age}  ?  BMI {bmi:.2f}  ?  {region.title()}")

        with st.container(border=True):
            st.subheader("What might you pay?")
            st.write("This educational estimate covers medical charges. Your share depends "
                     "on the care you receive and your insurance coverage.")
            st.divider()
            st.markdown("**Before your visit**")
            st.markdown(
                "- Ask your provider for a cost estimate for the services you expect.\n"
                "- Check with your insurer that the provider is in your network.\n"
                "- Ask how much of your deductible is left and what you?ll owe after that."
            )
            st.caption("For an insurance quote, contact your insurer directly.")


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
