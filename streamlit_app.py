"""
Streamlit dashboard for manually testing the deployed house-price predictor.

Simulates what a real frontend will do: collect feature values from a user,
POST them to the MLflow `/invocations` REST endpoint (the same endpoint
exposed by `run_deployment.py`), and display the returned prediction.

Run the deployment pipeline first so a prediction service is live:
    python run_deployment.py
Then launch this dashboard:
    streamlit run streamlit_app.py
"""

import requests
import streamlit as st

DEFAULT_URL = "http://127.0.0.1:8000/invocations"

# Default values taken from steps/dynamic_importer.py's sample row so the
# form starts in a known-good, previously-validated state.
DEFAULTS = {
    "MS SubClass": 60,
    "Lot Frontage": 65.0,
    "Lot Area": 8450,
    "Overall Qual": 7,
    "Overall Cond": 5,
    "Year Built": 2003,
    "Year Remod/Add": 2003,
    "Mas Vnr Area": 196.0,
    "BsmtFin SF 1": 706,
    "BsmtFin SF 2": 0,
    "Bsmt Unf SF": 150,
    "Total Bsmt SF": 856,
    "1st Flr SF": 856,
    "2nd Flr SF": 854,
    "Low Qual Fin SF": 0,
    "Gr Liv Area": 1710,
    "Bsmt Full Bath": 1,
    "Bsmt Half Bath": 0,
    "Full Bath": 2,
    "Half Bath": 1,
    "Bedroom AbvGr": 3,
    "Kitchen AbvGr": 1,
    "TotRms AbvGrd": 8,
    "Fireplaces": 0,
    "Garage Yr Blt": 2003,
    "Garage Cars": 2,
    "Garage Area": 548,
    "Wood Deck SF": 0,
    "Open Porch SF": 61,
    "Enclosed Porch": 0,
    "3Ssn Porch": 0,
    "Screen Porch": 0,
    "Pool Area": 0,
    "Misc Val": 0,
    "Mo Sold": 2,
    "Yr Sold": 2008,
}

FLOAT_FIELDS = {"Lot Frontage", "Mas Vnr Area"}

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.header("⚙️ Settings")
    endpoint_url = st.text_input("Prediction endpoint URL", value=DEFAULT_URL)
    st.caption(
        "Run `python run_deployment.py` first so a prediction service "
        "is live at this address."
    )
    st.divider()
    st.caption(
        "This dashboard simulates what a real frontend would do: collect "
        "feature values, POST them to the MLflow `/invocations` endpoint, "
        "and display the returned prediction."
    )

st.title("🏠 House Price Predictor")
st.caption("Fill in the house features below, then predict its sale price.")

result_placeholder = st.container()
st.divider()

with st.form("prediction_form"):
    values = {}

    tab1, tab2, tab3 = st.tabs(
        ["📐 Size & Lot", "⭐ Quality, Age & Rooms", "🚗 Garage, Outdoor & Sale"]
    )

    with tab1:
        col1, col2, col3 = st.columns(3)
        with col1:
            values["Lot Frontage"] = st.number_input("Lot Frontage", value=DEFAULTS["Lot Frontage"])
            values["Lot Area"] = st.number_input("Lot Area", value=DEFAULTS["Lot Area"])
            values["Gr Liv Area"] = st.number_input("Gr Liv Area (above ground)", value=DEFAULTS["Gr Liv Area"])
            values["1st Flr SF"] = st.number_input("1st Flr SF", value=DEFAULTS["1st Flr SF"])
        with col2:
            values["2nd Flr SF"] = st.number_input("2nd Flr SF", value=DEFAULTS["2nd Flr SF"])
            values["Low Qual Fin SF"] = st.number_input("Low Qual Fin SF", value=DEFAULTS["Low Qual Fin SF"])
            values["Total Bsmt SF"] = st.number_input("Total Bsmt SF", value=DEFAULTS["Total Bsmt SF"])
            values["Bsmt Unf SF"] = st.number_input("Bsmt Unf SF", value=DEFAULTS["Bsmt Unf SF"])
        with col3:
            values["BsmtFin SF 1"] = st.number_input("BsmtFin SF 1", value=DEFAULTS["BsmtFin SF 1"])
            values["BsmtFin SF 2"] = st.number_input("BsmtFin SF 2", value=DEFAULTS["BsmtFin SF 2"])
            values["Mas Vnr Area"] = st.number_input("Mas Vnr Area", value=DEFAULTS["Mas Vnr Area"])

    with tab2:
        col1, col2, col3 = st.columns(3)
        with col1:
            values["MS SubClass"] = st.number_input("MS SubClass", value=DEFAULTS["MS SubClass"])
            values["Overall Qual"] = st.slider("Overall Qual", 1, 10, DEFAULTS["Overall Qual"])
            values["Overall Cond"] = st.slider("Overall Cond", 1, 10, DEFAULTS["Overall Cond"])
            values["Year Built"] = st.number_input("Year Built", value=DEFAULTS["Year Built"], step=1)
        with col2:
            values["Year Remod/Add"] = st.number_input("Year Remod/Add", value=DEFAULTS["Year Remod/Add"], step=1)
            values["Bedroom AbvGr"] = st.number_input("Bedrooms Above Grade", value=DEFAULTS["Bedroom AbvGr"], step=1)
            values["Kitchen AbvGr"] = st.number_input("Kitchens Above Grade", value=DEFAULTS["Kitchen AbvGr"], step=1)
            values["TotRms AbvGrd"] = st.number_input("Total Rooms Above Grade", value=DEFAULTS["TotRms AbvGrd"], step=1)
        with col3:
            values["Full Bath"] = st.number_input("Full Bath", value=DEFAULTS["Full Bath"], step=1)
            values["Half Bath"] = st.number_input("Half Bath", value=DEFAULTS["Half Bath"], step=1)
            values["Bsmt Full Bath"] = st.number_input("Bsmt Full Bath", value=DEFAULTS["Bsmt Full Bath"], step=1)
            values["Bsmt Half Bath"] = st.number_input("Bsmt Half Bath", value=DEFAULTS["Bsmt Half Bath"], step=1)
            values["Fireplaces"] = st.number_input("Fireplaces", value=DEFAULTS["Fireplaces"], step=1)

    with tab3:
        col1, col2, col3 = st.columns(3)
        with col1:
            values["Garage Yr Blt"] = st.number_input("Garage Year Built", value=DEFAULTS["Garage Yr Blt"], step=1)
            values["Garage Cars"] = st.number_input("Garage Cars", value=DEFAULTS["Garage Cars"], step=1)
            values["Garage Area"] = st.number_input("Garage Area", value=DEFAULTS["Garage Area"])
            values["Wood Deck SF"] = st.number_input("Wood Deck SF", value=DEFAULTS["Wood Deck SF"])
        with col2:
            values["Open Porch SF"] = st.number_input("Open Porch SF", value=DEFAULTS["Open Porch SF"])
            values["Enclosed Porch"] = st.number_input("Enclosed Porch", value=DEFAULTS["Enclosed Porch"])
            values["3Ssn Porch"] = st.number_input("3-Season Porch", value=DEFAULTS["3Ssn Porch"])
            values["Screen Porch"] = st.number_input("Screen Porch", value=DEFAULTS["Screen Porch"])
        with col3:
            values["Pool Area"] = st.number_input("Pool Area", value=DEFAULTS["Pool Area"])
            values["Misc Val"] = st.number_input("Misc Val", value=DEFAULTS["Misc Val"])
            values["Mo Sold"] = st.slider("Month Sold", 1, 12, DEFAULTS["Mo Sold"])
            values["Yr Sold"] = st.number_input("Year Sold", value=DEFAULTS["Yr Sold"], step=1)

    submitted = st.form_submit_button("Predict price", use_container_width=True, type="primary")

if submitted:
    # Cast to the same types the model was trained on (float for the two
    # log/continuous fields, int for everything else) so the payload matches
    # what steps/dynamic_importer.py and sample_predict.py send.
    row = {
        key: (float(values[key]) if key in FLOAT_FIELDS else int(values[key]))
        for key in DEFAULTS
    }
    payload = {"dataframe_records": [row]}

    with result_placeholder:
        prediction = None
        with st.spinner("Requesting prediction..."):
            try:
                response = requests.post(endpoint_url, json=payload, timeout=10)
            except requests.exceptions.ConnectionError:
                st.error(
                    f"Could not reach {endpoint_url}. Is the prediction service running? "
                    "Start it with `python run_deployment.py`."
                )
            else:
                if response.status_code == 200:
                    prediction = response.json()
                    predicted_value = (
                        prediction["predictions"][0] if isinstance(prediction, dict) else prediction[0]
                    )
                    st.metric("Predicted Sale Price", f"${predicted_value:,.2f}")
                else:
                    st.error(f"Request failed with status {response.status_code}")
                    st.code(response.text)
                    prediction = None

        col_a, col_b = st.columns(2)
        with col_a:
            with st.expander("Request payload sent to the model"):
                st.json(payload)
        with col_b:
            if prediction is not None:
                with st.expander("Raw response"):
                    st.json(prediction)
else:
    with result_placeholder:
        st.info("Fill in the form below and click **Predict price** to see a result here.")
