# Author: Адилет Айдарбеков
# Project: HR Attrition Prediction API
# Description: FastAPI + Logistic Regression model for predicting employee attrition.






import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="HR Attrition Prediction API", version="1.1")

model = joblib.load("model_new.pkl")
scaler = joblib.load("scaler_new.pkl")

class EmployeeFeatures(BaseModel):
        OverTime: int
        MonthlyIncome: float
        DistanceFromHome: float
        JobRole: str
        JobSatisfaction: int
        Age: int
        EnvironmentSatisfaction: int
        YearsAtCompany: int
        WorkLifeBalance: int



@app.post("/predict")
async def predict(data: EmployeeFeatures):
        sample = data.model_dump()

        roles = [
                'JobRole_Human Resources',
                'JobRole_Laboratory Technician',
                'JobRole_Manager',
                'JobRole_Manufacturing Director',
                'JobRole_Research Director',
                'JobRole_Research Scientist',
                'JobRole_Sales Executive',
                'JobRole_Sales Representative']
        jobrole_encoded = [1 if f"JobRole_{sample['JobRole']}" == r else 0 for r in roles]

        numeric = np.array([
                sample['MonthlyIncome'],
                sample['DistanceFromHome'],
                sample['JobSatisfaction'],
                sample['Age'],
                sample['EnvironmentSatisfaction'],
                sample['YearsAtCompany'],
                sample['WorkLifeBalance']
        ], dtype=float).reshape(1, -1)

        scaled = scaler.transform(numeric)

        final_features = np.concatenate([[sample['OverTime']], scaled[0], jobrole_encoded]).reshape(1, -1)


        prob = model.predict_proba(final_features)[0][1]
        result = "Уйдет" if prob > 0.5 else "Останется"

        return {
                "prediction": result,
                "probability": f"{round(prob * 100, 1)}%"
        }


if __name__ == '__main__':
    uvicorn.run(app,host='127.0.0.2',port=8000)