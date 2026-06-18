import streamlit as st
import joblib

# Load model and scaler
model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")

st.title("Road Accident Prediction System")

# Inputs

road_type = st.selectbox("Road Type", [0, 1, 2])
num_lanes = st.number_input("Number of Lanes", min_value=1)
curvature = st.selectbox("Road Curvature", [0, 1, 2])
speed_limit = st.number_input("Speed Limit")
lighting = st.selectbox("Lighting", [0, 1, 2])
weather = st.selectbox("Weather", [0, 1, 2, 3])
road_signs_present = st.selectbox("Road Signs Present", [0, 1])
public_road = st.selectbox("Public Road", [0, 1])
time_of_day = st.selectbox("Time of Day", [0, 1, 2, 3])
holiday = st.selectbox("Holiday", [0, 1])
school_season = st.selectbox("School Season", [0, 1])
num_reported_accidents = st.number_input("Number of Reported Accidents", min_value=0)

if st.button("Predict Accident Risk"):

    data = [[
        road_type,
        num_lanes,
        curvature,
        speed_limit,
        lighting,
        weather,
        road_signs_present,
        public_road,
        time_of_day,
        holiday,
        school_season,
        num_reported_accidents
    ]]

    data = scaler.transform(data)

    prediction = model.predict(data)

    st.success(f"Predicted Accident Risk: {prediction[0]:.2f}")