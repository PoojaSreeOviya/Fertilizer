import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# =====================================
# LOAD TRAINED FILES
# =====================================
model = joblib.load("fertilizer_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")
scaler = joblib.load("scaler.pkl")

# Load dataset only for structure
df = pd.read_csv("fertilizer_recommendation.csv")

target = "Recommended_Fertilizer"

categorical_cols = [
    'Soil_Type',
    'Crop_Type',
    'Crop_Growth_Stage',
    'Season',
    'Irrigation_Type',
    'Previous_Crop',
    'Region'
]

numerical_cols = [
    col for col in df.columns
    if col not in categorical_cols + [target]
]

feature_order = categorical_cols + numerical_cols

# =====================================
# STREAMLIT UI
# =====================================
st.title("🌱 Fertilizer Recommendation System")

st.write("Enter crop and soil information to get fertilizer recommendation.")

# =====================================
# USER INPUT
# =====================================
user_input = {}

# Categorical inputs
for col in categorical_cols:
    options = df[col].unique().tolist()
    user_input[col] = st.selectbox(col, options)

# Numerical inputs
for col in numerical_cols:
    user_input[col] = st.number_input(col, value=float(df[col].mean()))

input_df = pd.DataFrame([user_input])

# =====================================
# PREDICTION
# =====================================
if st.button("Predict Fertilizer"):

    # Encode categorical
    for col in categorical_cols:
        input_df[col] = label_encoders[col].transform(input_df[col])

    # Scale numeric
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

    # Correct column order
    input_df = input_df[feature_order]

    # Prediction
    pred = model.predict(input_df)

    fertilizer = target_encoder.inverse_transform(pred)

    st.success(f"Recommended Fertilizer: {fertilizer[0]}")

    # =====================================
    # SHAP EXPLAINABILITY
    # =====================================
    st.subheader("Model Explanation")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)

    # For multiclass models
    if isinstance(shap_values, list):
        shap_val = shap_values[pred[0]]
    else:
        shap_val = shap_values

    fig, ax = plt.subplots()

    shap.plots.bar(
        shap.Explanation(
            values=shap_val[0],
            base_values=explainer.expected_value[pred[0]],
            data=input_df.iloc[0],
            feature_names=input_df.columns
        ),
        show=False
    )

    st.pyplot(fig)