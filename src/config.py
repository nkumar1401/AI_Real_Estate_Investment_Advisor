import os
from dotenv import load_dotenv
# src/config.py
DATA_PATH = 'data/raw_data/india_housing_prices.csv'
ARTIFACT_PATH = 'models/advisor_assets.pkl'
EXPERIMENT_NAME = "AI_Real_Estate_Investment_Advisor"


load_dotenv() # This looks for the .env file

GOV_API_KEY = os.getenv("GOV_API_KEY")

TIER_1_CITIES = ['Chennai', 'Pune', 'Mumbai', 'New Delhi', 'Bangalore', 'Hyderabad', 'Kolkata']

CATEGORICAL_COLS = [
    'State', 'City', 'Property_Type', 'Furnished_Status', 
    'Facing', 'Owner_Type', 'Security', 'Parking_Space', 'Availability_Status'
]

FEATURES = [
    'State', 'City', 'Property_Type', 'BHK', 'Size_in_SqFt', 
    'Price_in_Lakhs', 'Age_of_Property', 'Nearby_Schools', 
    'Nearby_Hospitals', 'Amenity_Count', 'Security', 'Parking_Space', 
    'Facing', 'Owner_Type', 'Availability_Status','AQI'
]
CITY_AQI_FALLBACK = {
    'Delhi': 380, 'Mumbai': 160, 'Bangalore': 85, 
    'Chennai': 95, 'Hyderabad': 110, 'Pune': 105, 'Kolkata': 210
}