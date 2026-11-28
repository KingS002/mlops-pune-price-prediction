
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.schemas import (
    PropertyInput,
    PriceResponse,
    HealthResponse,
    ModelInfoResponse,
    UCIPropertyInput,
    UCIPredictionResponse,
    UCIModelInfoResponse,
)

from src.uci_inference import (
    predict_uci_price,
    get_uci_model_info,
)

app = FastAPI(
    title="Property Price Prediction API",
    description="API serving the original Pune model and UCI Real Estate model.",
    version="2.0.0",
)

# CORS configuration for frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ORIGINAL PUNE MODEL ENDPOINTS
# Pune artifacts are loaded only when these endpoints are called.

@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="API is healthy and running.")


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    from src.inference import get_model_info

    info = get_model_info()
    return ModelInfoResponse(**info)


@app.post("/predict", response_model=PriceResponse)
def predict(data: PropertyInput):
    from src.inference import predict_price

    result = predict_price(data)
    return PriceResponse(**result)


# UCI REAL ESTATE MODEL ENDPOINTS

@app.get("/uci/health")
def uci_health_check():
    return {"status": "UCI model is healthy and running."}


@app.get("/uci/model/info", response_model=UCIModelInfoResponse)
def uci_model_info():
    info = get_uci_model_info()
    return UCIModelInfoResponse(**info)


@app.post("/uci/predict", response_model=UCIPredictionResponse)
def uci_predict(data: UCIPropertyInput):
    result = predict_uci_price(data)
    return UCIPredictionResponse(**result)
