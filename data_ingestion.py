import requests
import sqlite3
import pandas as pd
from datetime import datetime

def fetch_weather_data():
    """
    Fetches current weather data from the free Open-Meteo API.
    We are using London coordinates as an example.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": 51.5085, # London latitude
        "longitude": -0.1257, # London longitude
        "current_weather": True
    }
    
    print("Fetching data from Open-Meteo API...")
    try:
        response = requests.get(url, params=params)
        response.raise_for_status() # Raise an exception if the request fails (e.g., 404 or 500 errors)
        data = response.json()
        
        # Extract the current weather dictionary from the JSON response
        current_weather = data.get("current_weather", {})
        
        # Add a timestamp so we know exactly when we recorded this data point
        current_weather["fetch_timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Convert the dictionary into a Pandas DataFrame
        # Pandas makes it incredibly easy to write data into SQL databases
        df = pd.DataFrame([current_weather])
        print("Data successfully fetched and transformed:\n", df)
        return df
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data: {e}")
        return None

def save_to_database(df, db_name="mlops_project.db"):
    """
    Saves the Pandas DataFrame into a local SQLite database.
    """
    if df is None or df.empty:
        print("No data to save.")
        return
        
    print(f"Saving data to {db_name}...")
    try:
        # Connect to SQLite. If the file doesn't exist, sqlite3 will create it automatically.
        conn = sqlite3.connect(db_name)
        
        # Write the data to a table called 'weather_history'
        # if_exists='append' ensures we add new rows on subsequent runs instead of overwriting old data
        df.to_sql("weather_history", conn, if_exists="append", index=False)
        
        conn.close()
        print("Data successfully saved to the database!")
        
    except Exception as e:
        print(f"Error saving to database: {e}")

if __name__ == "__main__":
    print("--- Starting Data Ingestion Pipeline ---")
    
    # Step 1: Fetch the data
    weather_df = fetch_weather_data()
    
    # Step 2: Save it to the database
    save_to_database(weather_df)
    
    print("--- Pipeline Execution Complete ---")