from app.ml.predictor import predict_job

result = predict_job(
    title="Python Developer",
    company_profile="AI startup company",
    description="Looking for an experienced Python developer with FastAPI skills.",
    requirements="Python, FastAPI, SQL",
    benefits="Health insurance"
)

print(result)