import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import mlflow
import mlflow.sklearn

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
    """
    Prepares features (X) and target (y) for the model. 
    If you only ran the ingestion script a few times, you won't have enough data to train.
    This function adds some synthetic noise to duplicate the data so the script doesn't crash.
    """
    print(f"Original dataset size: {len(df)} rows.")
    
    if len(df) < 20:
        print("Not enough data to train properly. Generating synthetic historical variations for demonstration...")
        synthetic_dfs = [df]
        for _ in range(50):
            noise_df = df.copy()
            # Add random noise to windspeed and temperature to simulate different weather days
            noise_df['windspeed'] = noise_df['windspeed'] + np.random.normal(0, 5, len(noise_df))
            noise_df['temperature'] = noise_df['temperature'] + np.random.normal(0, 3, len(noise_df))
            synthetic_dfs.append(noise_df)
            
        df = pd.concat(synthetic_dfs, ignore_index=True)
        print(f"Expanded dataset size to {len(df)} rows.")

    # We will try to predict the temperature based on windspeed and winddirection
    features = ["windspeed", "winddirection"]
    target = "temperature"
    
    # Drop rows with missing values
    df = df.dropna(subset=features + [target])
    
    X = df[features]
    y = df[target]
    
    return X, y

def train_and_log_model(X, y):
    """
    Splits the data, trains a Random Forest model, and logs the experiment using MLflow.
    """
    # Split into 80% training data and 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Set the MLflow experiment name (it will create a folder called mlruns automatically)
    mlflow.set_experiment("Weather_Temperature_Prediction")
    
    # Start the MLflow tracking block
    print("Starting MLflow run...")
    with mlflow.start_run():
        
        # 1. Define model parameters
        n_estimators = 100
        max_depth = 5
        
        # Log parameters to MLflow
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        
        # 2. Train the model
        print(f"Training Random Forest (n_estimators={n_estimators}, max_depth={max_depth})...")
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        
        # 3. Make predictions and calculate metrics
        predictions = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        
        # Log metrics to MLflow
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        print(f"Model trained! Metrics - RMSE: {rmse:.2f}, MAE: {mae:.2f}")
        
        # 4. Save the model into MLflow
        # This packages the model, dependencies, and requirements into a standard format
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