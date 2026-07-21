"""
Serving API (REST) + gRPC server chạy song song.

2 model đang phục vụ:
  - Churn Prediction: POST /predict/churn
  - Next-Best-Offer (NBO): POST /predict/nbo - so sánh điểm propensity của
    3 sản phẩm (credit_card/savings/loan) cho từng khách, trả về sản phẩm
    có điểm cao nhất trong nhóm khách CHƯA sở hữu.

Ngoài ra còn expose CSR Profile Lookup: GET /csr/customer/{customer_id}
- tra cứu hồ sơ 360° đã mask PII (sandbox.mart_customer_360_masked)
cho công cụ CSR/RM, không liên quan tới ML model (app/csr_profile.py).

Bước "deploy": đọc model đang gán alias "production" từ MLflow Model
Registry (app/model_loader.py). Bước "monitor": log mọi prediction + expose
/metrics dạng Prometheus (app/monitoring.py).
"""

import logging
import os
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import csr_profile, monitoring
from app.grpc_server import start_grpc_server
from app.model_loader import (
    ALL_REGISTRIES,
    churn_registry,
    nbo_registries,
    reload_all,
    start_background_reloader,
)
from app.models.churn.schemas import ChurnPredictRequest, ChurnPredictResponse
from app.models.nbo.schemas import NBOPredictRequest, NBOPredictResponse
from app.predict_logic import CustomerNotFoundError, ModelNotReadyError, predict_churn, predict_nbo
from app.schemas import CustomerProfileResponse, HealthResponse

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("serving_api")

GRPC_PORT = int(os.environ.get("GRPC_PORT", "50051"))

app = FastAPI(title="Lakehouse ML Serving API", version="1.0.0")

# Giữ reference tới gRPC server - nếu không, Python có thể garbage-collect
# object này và làm gRPC server tự dừng ngay sau khi start (gotcha của grpcio).
_grpc_server = None


@app.on_event("startup")
def on_startup() -> None:
    monitoring.ensure_table()
    for reg in ALL_REGISTRIES:
        loaded = reg.load()
        if not loaded and not reg.is_ready():
            logger.warning(
                "[%s] Chưa có model ở alias 'production' - endpoint liên quan sẽ trả 503 "
                "cho tới khi Airflow retrain DAG promote 1 version",
                reg.model_name,
            )
    start_background_reloader()
    global _grpc_server
    _grpc_server = start_grpc_server(GRPC_PORT)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if all(r.is_ready() for r in ALL_REGISTRIES) else "partial",
        churn_model_version=str(churn_registry.version) if churn_registry.version else None,
        nbo_model_versions={
            p: str(r.version) if r.version else None for p, r in nbo_registries.items()
        },
    )


@app.get("/model/info")
def model_info() -> dict:
    return {
        "churn": {"model_name": churn_registry.model_name, "version": churn_registry.version},
        "nbo": {
            p: {"model_name": r.model_name, "version": r.version}
            for p, r in nbo_registries.items()
        },
    }


@app.post("/model/reload")
def reload_model() -> dict:
    return reload_all()


@app.post("/predict/churn", response_model=ChurnPredictResponse)
def predict_churn_endpoint(req: ChurnPredictRequest) -> ChurnPredictResponse:
    start = time.time()
    try:
        result = predict_churn(req.customer_id)
    except ModelNotReadyError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except CustomerNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    monitoring.PREDICTION_LATENCY.labels(model_name=churn_registry.model_name).observe(time.time() - start)
    return ChurnPredictResponse(**result)


@app.post("/predict/nbo", response_model=NBOPredictResponse)
def predict_nbo_endpoint(req: NBOPredictRequest) -> NBOPredictResponse:
    start = time.time()
    try:
        result = predict_nbo(req.customer_id)
    except CustomerNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    monitoring.PREDICTION_LATENCY.labels(model_name="nbo_ensemble").observe(time.time() - start)
    return NBOPredictResponse(**result)


@app.get("/csr/customer/{customer_id}", response_model=CustomerProfileResponse)
def get_customer_profile(customer_id: int) -> CustomerProfileResponse:
    profile = csr_profile.fetch_customer_profile(customer_id)
    if profile is None:
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy customer_id {customer_id} trong sandbox.mart_customer_360_masked",
        )
    return CustomerProfileResponse(**profile)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
