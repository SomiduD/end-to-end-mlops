from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import os
import glob
import pickle

app = FastAPI(
    title="Weather Prediction API",
    description="An API that predicts temperature based on wind patterns using a trained model.",
    version="1.0.0"A
)

class WeatherInput(BaseModel):
    windspeed: float
    winddirection: float

model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        # 1. Search for any standard pickle file or mlflow model artifact in the workspace
        # This scans the entire mlruns folder automatically for a model.pkl file
        model_paths = glob.glob("mlruns/**/model.pkl", recursive=True)
        
        if not model_paths:
            # Fallback search for any jobby/pkl files anywhere in the project
            model_paths = glob.glob("**/*.pkl", recursive=True)

        if model_paths:
            # Pick the most recently modified model file
            latest_model_path = max(model_paths, key=os.path.getmtime)
            print(f"Loading model from local path: {latest_model_path}")
            
            with open(latest_model_path, "rb") as f:
                model = pickle.load(f)
                
            print("Model loaded successfully!")
        else:
            print("Warning: No model .pkl files found via glob search. Please run model_training.py.")
            
    except Exception as e:
        print(f"Error loading model: {e}")

@app.post("/predict")
def predict_temperature(data: WeatherInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded. Cannot make predictions.")
        
    try:
        input_data = pd.DataFrame([{
            "windspeed": data.windspeed,
            "winddirection": data.winddirection
        }])
        
        prediction = model.predict(input_data)
        
        return {
            "predicted_temperature": round(float(prediction[0]), 2),
            "unit": "Celsius"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

@app.get("/")
def health_check():
    return {"status": "online", "model_loaded": model is not None}