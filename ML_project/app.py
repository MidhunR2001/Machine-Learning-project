import pickle as pk

import pandas as pd
import streamlit as st


st.header("Car Price Prediction ML Model")

with open("model.pkl", "rb") as file:
    model = pk.load(file)

cars_data = pd.read_csv("Cardetails.csv")


def get_brand_name(car_name):
    return str(car_name).split()[0].strip()


cars_data["name"] = cars_data["name"].apply(get_brand_name)

# These mappings must match the encodings used when training model.pkl.
brand_names = [
    "Maruti", "Skoda", "Honda", "Hyundai", "Toyota", "Ford", "Renault",
    "Mahindra", "Tata", "Chevrolet", "Datsun", "Jeep", "Mercedes-Benz",
    "Mitsubishi", "Audi", "Volkswagen", "BMW", "Nissan", "Lexus",
    "Jaguar", "Land", "MG", "Volvo", "Daewoo", "Kia", "Fiat", "Force",
    "Ambassador", "Ashok", "Isuzu", "Opel",
]
brand_map = {brand: number for number, brand in enumerate(brand_names, start=1)}

fuel_map = {"Diesel": 1, "Petrol": 2, "LPG": 3, "CNG": 4}
seller_type_map = {"Individual": 1, "Dealer": 2, "Trustmark Dealer": 3}
transmission_map = {"Manual": 1, "Automatic": 2}
owner_map = {
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
    "Test Drive Car": 5,
}

# Selectboxes first
name = st.selectbox("Select Car Brand", sorted(cars_data["name"].dropna().unique()))
fuel = st.selectbox("Fuel Type", sorted(cars_data["fuel"].dropna().unique()))
seller_type = st.selectbox(
    "Seller Type", sorted(cars_data["seller_type"].dropna().unique())
)
transmission = st.selectbox(
    "Transmission Type", sorted(cars_data["transmission"].dropna().unique())
)
owner = st.selectbox("Owner", sorted(cars_data["owner"].dropna().unique()))

# Sliders after the selectboxes
year = st.slider("Car Manufactured Year", 1994, 2024, 2015)
km_driven = st.slider("Number of Km Driven", 11, 200000, 50000)
mileage = st.slider("Car Mileage", 10, 40, 15)
engine = st.slider("Engine CC", 700, 5000, 1350)
max_power = st.slider("Maximum Power", 0, 200, 100)
seats = st.slider("Number of Seats", 4, 10, 5)

if st.button("Predict"):
    input_data = pd.DataFrame(
        [[
            name, year, km_driven, fuel, seller_type,
            transmission, owner, mileage, engine, max_power, seats,
        ]],
        columns=[
            "name", "year", "km_driven", "fuel", "seller_type",
            "transmission", "owner", "mileage", "engine", "max_power", "seats",
        ],
    )

    mappings = {
        "name": brand_map,
        "fuel": fuel_map,
        "seller_type": seller_type_map,
        "transmission": transmission_map,
        "owner": owner_map,
    }

    for column, mapping in mappings.items():
        input_data[column] = input_data[column].map(mapping)

    if input_data.isna().any().any():
        st.error(
            "A selected category has no numeric mapping. Check that your mappings "
            "match the categories and encodings used to train model.pkl."
        )
    else:
        try:
            prediction = model.predict(input_data)
            st.success(f"Estimated car price: ₹{float(prediction[0]):,.0f}")
        except Exception as error:
            st.error(f"Prediction failed: {error}")