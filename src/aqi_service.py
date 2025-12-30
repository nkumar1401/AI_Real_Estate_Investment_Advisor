# src/aqi_service.py
import requests
from src.config import GOV_API_KEY, CITY_AQI_FALLBACK

def get_live_aqi(city_name):
    if not GOV_API_KEY:
        return CITY_AQI_FALLBACK.get(city_name, 100)
    
    try:
        # Official Government API Endpoint
        url = f"https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1713d038ade?api-key={GOV_API_KEY}&format=json&filters[city]={city_name}"
        response = requests.get(url, timeout=5)
        data = response.json()
        
        # Extracting the Index_Value from the first station record
        records = data.get('records', [])
        if records:
            # Look for the 'Index_Value' pollutant
            for r in records:
                if r.get('pollutant_id') == 'Index_Value':
                    return int(r.get('pollutant_avg', 100))
        
        return CITY_AQI_FALLBACK.get(city_name, 100)
    except:
        return CITY_AQI_FALLBACK.get(city_name, 100)