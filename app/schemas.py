from pydantic import BaseModel


class PredictionRequest(BaseModel):
    title: str
    company_profile: str
    description: str
    requirements: str
    benefits: str


class PredictionResponse(BaseModel):
    prediction: str