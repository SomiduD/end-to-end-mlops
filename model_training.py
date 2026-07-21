import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import mlflow
import mlflow.sklearn
import pickle
import os

def load_data(db_name="mlops_project.db"):
    """
    Connects to the local SQLite database and loads the weather data into a Pandas DataFrame.
    """
    try:
        conn = sqlite3.connect(db_name)
        df = pd.read_sql("SELECT * FROM weather_history", conn)
        conn.close()
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def prepare_data(df):
    print(f"Original dataset size: {len(df)} rows.")
    
    if len(df) < 20:
        print("Not enough data to train properly. Generating synthetic historical variations for demonstration...")
        synthetic_dfs = [df]
        for _ in range(50):
            noise_df = df.copy()
            noise_df['windspeed'] = noise_df['windspeed'] + np.random.normal(0, 5, len(noise_df))
            noise_df['temperature'] = noise_df['temperature'] + np.random.normal(0, 3, len(noise_df))
            synthetic_dfs.append(noise_df)
            
        df = pd.concat(synthetic_dfs, ignore_index=True)
        print(f"Expanded dataset size to {len(df)} rows.")

    features = ["windspeed", "winddirection"]
    target = "temperature"
    
    df = df.dropna(subset=features + [target])
    
    X = df[features]
    y = df[target]
    
    return X, y

def train_and_log_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    mlflow.set_experiment("Weather_Temperature_Prediction")
    
    print("Starting MLflow run...")
    with mlflow.start_run():
        n_estimators = 100
        max_depth = 5
        
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        
        print(f"Training Random Forest (n_estimators={n_estimators}, max_depth={max_depth})...")
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        print(f"Model trained! Metrics - RMSE: {rmse:.2f}, MAE: {mae:.2f}")
        
        # Save a direct standalone pickle file so FastAPI can load it instantly without wrappers
        os.makedirs("model_dir", exist_ok=True)
        model_path = "model_dir/weather_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        print(f"Standalone model saved directly to {model_path}")
        
        mlflow.sklearn.log_model(model, "random_forest_weather_model")
        print("Run completely logged to MLflow!")

if __name__ == "__main__":
    print("--- Starting ML Training Pipeline ---")
    df = load_data()
    if df is not None and not df.empty:
        X, y = prepare_data(df)
        train_and_log_model(X, y)
    else:
        print("No data found. Please run data_ingestion.py first.")
    print("--- Pipeline Execution Complete ---")