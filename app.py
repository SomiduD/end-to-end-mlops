from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import pickle
import os

app = FastAPI(
    title="Weather Prediction API",
    description="An API that predicts temperature based on wind patterns using a trained model.",
    version="1.0.0"
)

class WeatherInput(BaseModel):
    windspeed: float
    winddirection: float

model = None

@app.on_event("startup")
def load_model():
    global model
    model_path = "model_dir/weather_model.pkl"
    try:
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            print("Direct model loaded successfully!")
        else:
            print("Warning: Model pickle file not found. Please run model_training.py.")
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