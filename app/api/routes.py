from fastapi import APIRouter

from app.schemas import PredictionRequest, PredictionResponse
from app.ml.predictor import predict_job

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    result = predict_job(
        title=request.title,
        company_profile=request.company_profile,
        description=request.description,
        requirements=request.requirements,
        benefits=request.benefits,
    )

    return result