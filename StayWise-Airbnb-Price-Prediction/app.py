
import streamlit as st
import mlflow
import mlflow.sklearn
import pandas as pd

from preprocessing import load_data



# Page Confirguration


st.set_page_config(
    page_title="StayWise | Price Predictor",
    page_icon="🏡",
    layout="wide"
)

 # Load the trained model from MLflow Model Registry

mlflow.set_tracking_uri("sqlite:///mlflow.db")


@st.cache_resource
def load_model():
    model_uri = "models:/StayWise-Price-Predictor/2"
    return mlflow.sklearn.load_model(model_uri)


@st.cache_data
def load_options():
    df = load_data()

    # Get neighbourhoods for each borough
    group_to_neighbourhoods = (
        df.groupby("neighbourhood_group")["neighbourhood"]
        .apply(lambda x: sorted(x.dropna().unique()))
        .to_dict()
    )

    groups = sorted(group_to_neighbourhoods.keys())

    # Calculate representative coordinates for each neighbourhood
    coordinates = (
        df.groupby(
            ["neighbourhood_group", "neighbourhood"]
        )[["latitude", "longitude"]]
        .median()
        .to_dict("index")
    )

    return groups, group_to_neighbourhoods, coordinates


model = load_model()

groups, group_to_neighbourhoods, coordinates = load_options()


# Frontend Styling

st.markdown("""
<style>
    .stApp {
        background-color: #FAF8F5;
    }

    h1, h2, h3 {
        color: #49352A;
    }

    .subtitle {
        color: #78685C;
        font-size: 16px;
    }

    div.stButton > button {
        background-color: #795548;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 12px 24px;
        font-weight: bold;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #5D4037;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


st.title("🏡 StayWise")

st.markdown(
    '<p class="subtitle">Smart Airbnb Nightly Price Prediction</p>',
    unsafe_allow_html=True
)

st.divider()

st.write(
    "Enter the details of an Airbnb listing below. "
    "StayWise will estimate its nightly price."
)


# subheader for property location

st.subheader("📍 Property Location")

col1, col2 = st.columns(2)

with col1:

    neighbourhood_group = st.selectbox(
        "Neighbourhood Group",
        groups
    )

    neighbourhoods = group_to_neighbourhoods.get(
        neighbourhood_group, []
    )

    neighbourhood = st.selectbox(
        "Neighbourhood",
        neighbourhoods
    )


# Automatically retrieve coordinates
location_coordinates = coordinates[
    (neighbourhood_group, neighbourhood)
]

latitude = location_coordinates["latitude"]
longitude = location_coordinates["longitude"]


with col2:

    st.markdown("**Latitude**")
    st.code(f"{latitude:.6f}")

    st.markdown("**Longitude**")
    st.code(f"{longitude:.6f}")

    st.caption(
        "Coordinates are automatically selected using "
        "the representative location of the neighbourhood."
    )


st.divider()


# Subheader for property details


st.subheader("🏠 Property Details")

col3, col4 = st.columns(2)

with col3:

    room_type = st.selectbox(
        "Room Type",
        [
            "Entire home/apt",
            "Private room",
            "Shared room"
        ]
    )

    minimum_nights = st.number_input(
        "Minimum Nights",
        min_value=1,
        max_value=365,
        value=2
    )


with col4:

    availability_365 = st.slider(
        "Availability (days per year)",
        min_value=0,
        max_value=365,
        value=200
    )

    calculated_host_listings_count = st.number_input(
        "Host's Total Listings",
        min_value=1,
        max_value=1000,
        value=1
    )


st.divider()


# Review Information

st.subheader("⭐ Review Information")

col5, col6 = st.columns(2)

with col5:

    number_of_reviews = st.number_input(
        "Number of Reviews",
        min_value=0,
        max_value=1000,
        value=40
    )


with col6:

    reviews_per_month = st.number_input(
        "Reviews Per Month",
        min_value=0.0,
        max_value=100.0,
        value=2.5,
        step=0.1
    )


st.divider()

#predict button

if st.button("Predict Nightly Price"):

    new_listing = pd.DataFrame([{
        "id": 999999,
        "name": "New StayWise Listing",
        "host_id": 888888,
        "host_name": "Test Host",
        "neighbourhood_group": neighbourhood_group,
        "neighbourhood": neighbourhood,
        "latitude": latitude,
        "longitude": longitude,
        "room_type": room_type,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "last_review": None,
        "reviews_per_month": reviews_per_month,
        "calculated_host_listings_count":
            calculated_host_listings_count,
        "availability_365": availability_365
    }])

    try:

        predicted_price = model.predict(new_listing)[0]

        st.success("Prediction completed successfully!")

        st.metric(
            label="Estimated Nightly Price",
            value=f"${predicted_price:,.2f}"
        )

        st.caption(
            "This is a model estimate based on historical "
            "New York City Airbnb data from 2019."
        )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


st.divider()

st.caption(
    "StayWise | AI-Powered Airbnb Price Prediction | "
    "Powered by Scikit-learn and MLflow"
)
