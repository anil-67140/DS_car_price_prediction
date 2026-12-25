import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.service import ARTIFACTS, predict  # noqa: E402

st.set_page_config(page_title="Car Price Estimator", page_icon="🚗", layout="wide")
REPORTS, FIGURES = ARTIFACTS / "reports", ARTIFACTS / "figures"


@st.cache_data
def load_data():
    return pd.read_csv(ARTIFACTS / "data" / "clean_used_cars_pakistan.csv")


def lakh(x):
    return f"PKR {x / 1e5:,.2f} lakh"


data = load_data()
st.title("🚗 Used-Car Price Estimator: Pakistan")
st.caption("Estimates are based on 2021 listing prices, not today's market.")
estimate_tab, market_tab, model_tab = st.tabs(["Estimate", "Market insights", "Model performance"])

with estimate_tab:
    a, b, c = st.columns(3)
    make = a.selectbox("Brand", sorted(data["make"].unique()))
    by_make = data[data["make"] == make]
    model = b.selectbox("Model", sorted(by_make["model"].unique()))
    by_model = by_make[by_make["model"] == model]
    version = c.selectbox("Version", by_model["version"].value_counts().index)
    typical = by_model[by_model["version"] == version]
    year = a.slider("Model year", 1980, 2021, int(typical["make_year"].median()))
    cc_default = typical["cc"].median()
    cc = b.number_input("Engine (cc)", 500, 7000, int(cc_default) if pd.notna(cc_default) else 1300)
    mileage = c.number_input("Mileage (km)", 0, 1_000_000, 60_000, step=5_000)
    transmission = a.selectbox("Transmission", ["Manual", "Automatic"],
                               index=int(typical["transmission"].mode()[0] == "Automatic"))
    assembly = b.selectbox("Assembly", ["Local", "Imported"],
                           index=int(typical["assembly"].mode()[0] == "Imported"))
    city = c.selectbox("Registered city", data["registered_city"].value_counts().index)

    if st.button("Estimate price", type="primary", width="stretch"):
        try:
            out = predict(dict(make=make, model=model, version=version, make_year=year, cc=cc,
                               mileage=mileage, transmission=transmission, assembly=assembly,
                               registered_city=city))
        except (ValueError, RuntimeError) as err:
            st.error(str(err))
        else:
            x, y, z = st.columns(3)
            x.metric("Low", lakh(out["low"]))
            y.metric("Estimate", lakh(out["predicted_price"]))
            z.metric("High", lakh(out["high"]))
            for w in out["warnings"]:
                st.warning(w)
            st.subheader(f"Similar listings ({len(by_model):,} {make} {model})")
            near = by_model.iloc[(by_model["make_year"] - year).abs().argsort()[:10]]
            st.dataframe(near, hide_index=True, width="stretch")

with market_tab:
    a, b, c = st.columns(3)
    a.metric("Listings", f"{len(data):,}")
    b.metric("Brands", data["make"].nunique())
    c.metric("Median price", lakh(data["price"].median()))
    brands = st.multiselect("Compare brands", sorted(data["make"].unique()), ["Toyota", "Honda", "Suzuki"])
    view = data[data["make"].isin(brands)] if brands else data
    st.subheader("Median price by model year (lakh)")
    st.line_chart(view.groupby("make_year")["price"].median() / 1e5)
    st.subheader("Listings by brand")
    st.bar_chart(data["make"].value_counts().head(12))

with model_tab:
    meta = pd.read_json(REPORTS / "metadata.json", typ="series")
    m = meta["test_metrics"]
    cols = st.columns(4)
    cols[0].metric("Test MAE", lakh(m["MAE"]))
    cols[1].metric("R²", f"{m['R2']:.3f}")
    cols[2].metric("Median error", f"{m['MedAPE_%']:.1f}%")
    cols[3].metric("Within ±20%", f"{m['within_20%']:.1f}%")
    st.subheader(f"Model comparison (selected: {meta['model_name']})")
    st.dataframe(pd.read_csv(REPORTS / "model_comparison_cv.csv", index_col=0), width="stretch")
    for name in ["11_diagnostics", "12_error_by_segment", "13_permutation_importance"]:
        st.image(str(FIGURES / f"{name}.png"))
