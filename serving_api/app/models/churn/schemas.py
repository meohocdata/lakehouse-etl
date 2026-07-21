from pydantic import BaseModel


class ChurnPredictRequest(BaseModel):
    customer_id: int


class ChurnPredictResponse(BaseModel):
    customer_id: int
    churn_probability: float
    risk_level: str
    model_version: str
