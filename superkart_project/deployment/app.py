import os
import streamlit as st
import pandas as pd
import joblib

# Load the regression model committed by the pipeline
model_path = os.path.join(os.path.dirname(__file__), "best_superkart_sales_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI for SuperKart Sales Forecast
st.title("🛒 SuperKart Store Sales Forecast")
st.write("Enter the product and store features to forecast the total sales revenue.")

# Collect user input matching SuperKart columns
col1, col2 = st.columns(2)

with col1:
    st.header("Product Details")
    Product_Weight = st.number_input("Product Weight (g)", min_value=0.0, max_value=100.0, value=12.0)
    Product_Sugar_Content = st.selectbox("Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
    Product_Allocated_Area = st.slider("Allocated Display Area Ratio", 0.0, 1.0, 0.05)
    Product_Type = st.selectbox("Product Category/Type", [
        "Snack Foods", "Fruits and Vegetables", "Household", "Frozen Foods", 
        "Dairy", "Canned", "Baking Goods", "Health and Hygiene", 
        "Soft Drinks", "Meat", "Breads", "Hard Drinks", "Others"
    ])
    Product_MRP = st.number_input("Product Maximum Retail Price (MRP)", min_value=0.0, value=140.0)

with col2:
    st.header("Store Details")
    Store_Id = st.selectbox("Store ID", [f"OUT0{i}" for i in range(10, 50)] + ["OUT013", "OUT027", "OUT035", "OUT046", "OUT049"])
    Store_Establishment_Year = st.number_input("Store Establishment Year", min_value=1950, max_value=2026, value=1999)
    Store_Size = st.selectbox("Store Size", ["Medium", "Small", "High"])
    Store_Location_City_Type = st.selectbox("City Tier / Location Type", ["Tier 1", "Tier 2", "Tier 3"])
    Store_Type = st.selectbox("Store Type", ["Supermarket Type1", "Supermarket Type2", "Supermarket Type3", "Grocery Store"])

# Prepare input DataFrame
input_data = pd.DataFrame([{
    'Product_Weight': Product_Weight,
    'Product_Sugar_Content': Product_Sugar_Content,
    'Product_Allocated_Area': Product_Allocated_Area,
    'Product_Type': Product_Type,
    'Product_MRP': Product_MRP,
    'Store_Id': Store_Id,
    'Store_Establishment_Year': Store_Establishment_Year,
    'Store_Size': Store_Size,
    'Store_Location_City_Type': Store_Location_City_Type,
    'Store_Type': Store_Type
}])

# Predict button
if st.button("Forecast Sales"):
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Total Store Sales: ${prediction:,.2f}")
