import requests
import pandas as pd
from config import GOV_API_KEY # Store your key in config

class AQIService:
    def __init__(self):
        self.api_url = f"https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1713d038ade?api-key={GOV_API_KEY}&format=json"

    def fetch_live_aqi(self, target_city):
        """
        Fetches the latest AQI for a specific city from CPCB servers.
        """
        try:
            response = requests.get(self.api_url)
            data = response.json()
            
            # Filter the records for the specific city
            records = data.get('records', [])
            city_data = [r for r in records if r['city'].lower() == target_city.lower()]
            
            if city_data:
                # AQI is usually stored in 'pollutant_avg' where pollutant_id is 'Index_Value'
                # For simplicity, we take the average index value found
                aqi_values = [int(r['pollutant_avg']) for r in city_data if r['pollutant_id'] == 'Index_Value']
                return sum(aqi_values) / len(aqi_values) if aqi_values else 100
            return 100 # Default fallback
        except Exception as e:
            print(f"📡 API Connection Error: {e}")
            return 100