import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


# Load dataset
df = pd.read_csv("data/uber.csv")

# Clean data
df = df.drop(columns=['Unnamed: 0', 'key'])

df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])

df['hour'] = df['pickup_datetime'].dt.hour

# Create distance feature
df['distance'] = np.sqrt(
    (df['dropoff_longitude'] - df['pickup_longitude'])**2 +
    (df['dropoff_latitude'] - df['pickup_latitude'])**2
)

# Remove unrealistic values
df = df[(df['passenger_count'] > 0) & (df['passenger_count'] <= 6)]
df = df[(df['fare_amount'] > 0) & (df['fare_amount'] < 100)]
df = df[(df['distance'] > 0.001) & (df['distance'] < 1)]

# Remove missing values
df = df.dropna(subset=['distance', 'fare_amount'])

# Features and target
X = df[['distance', 'passenger_count', 'hour']]
y = df['fare_amount']

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Streamlit UI
st.set_page_config(page_title="Uber Fare Predictor", layout="centered")

st.title("🚖 Uber Fare Prediction App")

st.markdown("""
This application predicts Uber fare prices using a Machine Learning model trained on Uber trip data.

Adjust the trip details below to generate a fare prediction.
""")

st.divider()

# User Inputs
distance = st.slider("📍 Trip Distance", 0.001, 1.0, 0.05)

passenger_count = st.slider("👥 Passenger Count", 1, 6, 1)

hour = st.slider("🕒 Hour of Day", 0, 23, 12)

st.divider()

# Prediction Input
input_data = pd.DataFrame({
    'distance': [distance],
    'passenger_count': [passenger_count],
    'hour': [hour]
})

prediction = model.predict(input_data)

# Display Prediction
st.subheader("💰 Predicted Fare")

zar_prediction = prediction[0] * 18.5

st.success(f"Estimated Fare Amount: R{zar_prediction:.2f}")

# Model Score
score = model.score(X_test, y_test)

st.info(f"Model Accuracy (R² Score): {score:.2f}")