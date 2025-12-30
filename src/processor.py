# src/processor.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from src.config import TIER_1_CITIES, CATEGORICAL_COLS

class DataProcessor:
    def __init__(self):
        self.le_dict = {}

    def engineer_features(self, df):
        print("[1/3] Engineering World-Class Features...")
        
        # 1. Amenity Density
        df['Amenity_Count'] = df['Amenities'].apply(lambda x: len(str(x).split(',')))

        # 2. Dynamic Growth Logic
        def calculate_future_val(row):
            rate = 0.09 if row['City'] in TIER_1_CITIES else 0.07
            if row['Security'] == 'Yes': rate += 0.005
            if row['Parking_Space'] == 'Yes': rate += 0.005
            if row['Facing'] in ['North', 'East']: rate += 0.01 
            return row['Price_in_Lakhs'] * ((1 + rate) ** 5)

        df['Future_Price_5Y'] = df.apply(calculate_future_val, axis=1)

        # 3. Investment Classification
        city_median = df.groupby('City')['Price_per_SqFt'].transform('median')
        df['Is_Good_Investment'] = (
            (df['Price_per_SqFt'] < city_median) & 
            (df['Security'] == 'Yes') & 
            (df['BHK'] >= 2)
        ).astype(int)

        # 4. Encoding
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.le_dict[col] = le
            
        return df