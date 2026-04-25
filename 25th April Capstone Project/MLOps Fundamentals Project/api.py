from fastapi import FastAPI
import pandas as pd
import numpy as np
import pickle

app = FastAPI()

# load model
model = pickle.load(open("model/model.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "Retail Demand API Working"}

@app.post("/predict")
def predict(data: dict):
    try:
        # input from JSON
        features = np.array([
            data["Temperature"],
            data["Vibration"],
            data["Pressure"],
            data["Humidity"]
        ]).reshape(1, -1)

        prediction = model.predict(features)

        return {
            "predicted_failure": int(prediction[0])
        }

    except Exception as e:
        return {"error": str(e)}