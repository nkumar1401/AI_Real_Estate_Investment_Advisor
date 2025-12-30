# src/processor.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from src.config import TIER_1_CITIES, CATEGORICAL_COLS
from src.aqi_service import get_live_aqi

class DataProcessor:
    def __init__(self):
        self.le_dict = {}

    def engineer_features(self, df):
        print("[1/3] Engineering World-Class Features...")
        
        # 1. Basic Features
        df['Amenity_Count'] = df['Amenities'].apply(lambda x: len(str(x).split(',')))

        # 2. INTEGRATE AQI FIRST (Environmental Intelligence)
        print("🌍 Fetching Live Environmental Data (AQI)...")
        unique_cities = df['City'].unique()
        # Optimization: Fetch AQI once per unique city to save API quota
        aqi_map = {city: get_live_aqi(city) for city in unique_cities}
        df['AQI'] = df['City'].map(aqi_map)

        # 3. DYNAMIC GROWTH LOGIC (Uses the AQI column created above)
        def calculate_future_val(row):
            # Base City Tier Rate
            rate = 0.09 if row['City'] in TIER_1_CITIES else 0.07
            
            # Premium Adjustments
            if row['Security'] == 'Yes': rate += 0.005
            if row['Parking_Space'] == 'Yes': rate += 0.005
            if row['Facing'] in ['North', 'East']: rate += 0.01 
            
            # Environmental Risk Penalty/Bonus
            if row['AQI'] > 250: 
                rate -= 0.02   # Severe pollution drops ROI
            elif row['AQI'] < 100: 
                rate += 0.005  # Clean air premium
                
            return row['Price_in_Lakhs'] * ((1 + rate) ** 5)

        print("📈 Calculating 5-Year Projections...")
        df['Future_Price_5Y'] = df.apply(calculate_future_val, axis=1)

        # 4. INVESTMENT CLASSIFICATION (Alpha Score)
        city_median = df.groupby('City')['Price_per_SqFt'].transform('median')
        df['Is_Good_Investment'] = (
            (df['Price_per_SqFt'] < city_median) & 
            (df['AQI'] <= 180) &  # Property must be in a breathable zone
            (df['Security'] == 'Yes') & 
            (df['BHK'] >= 2)
        ).astype(int)

        # 5. CATEGORICAL ENCODING
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.le_dict[col] = le
            
        return df