"""
gRPC server chạy song song với REST (port riêng, không chặn FastAPI).
Đăng ký cả 2 service: ChurnPredictionService và NBOPredictionService,
dùng chung logic dự đoán (app/predict_logic.py) với endpoint REST tương ứng.
"""

import logging
import os
import sys
from concurrent import futures

import grpc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models", "churn"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models", "nbo"))
import churn_pb2  # noqa: E402
import churn_pb2_grpc  # noqa: E402
import nbo_pb2  # noqa: E402
import nbo_pb2_grpc  # noqa: E402

from app.model_loader import churn_registry, nbo_registries  # noqa: E402
from app.predict_logic import (  # noqa: E402
    CustomerNotFoundError,
    ModelNotReadyError,
    predict_churn,
    predict_nbo,
)

logger = logging.getLogger("grpc_server")


class ChurnPredictionServicer(churn_pb2_grpc.ChurnPredictionServiceServicer):
    def PredictChurn(self, request, context):
        try:
            result = predict_churn(request.customer_id)
        except ModelNotReadyError as e:
            context.abort(grpc.StatusCode.UNAVAILABLE, str(e))
        except CustomerNotFoundError as e:
            context.abort(grpc.StatusCode.NOT_FOUND, str(e))

        return churn_pb2.ChurnResponse(
            customer_id=result["customer_id"],
            churn_probability=result["churn_probability"],
            risk_level=result["risk_level"],
            model_version=result["model_version"],
        )

    def HealthCheck(self, request, context):
        return churn_pb2.HealthResponse(
            status="ok" if churn_registry.is_ready() else "no_model",
            model_version=str(churn_registry.version) if churn_registry.version else "",
        )


class NBOPredictionServicer(nbo_pb2_grpc.NBOPredictionServiceServicer):
    def PredictNBO(self, request, context):
        try:
            result = predict_nbo(request.customer_id)
        except CustomerNotFoundError as e:
            context.abort(grpc.StatusCode.NOT_FOUND, str(e))

        return nbo_pb2.NBOResponse(
            customer_id=result["customer_id"],
            recommended_product=result["recommended_product"] or "",
            recommended_score=result["recommended_score"] or 0.0,
            scores=result["scores"],
            already_has=result["already_has"],
            model_versions=result["model_versions"],
        )

    def HealthCheck(self, request, context):
        versions = {p: str(reg.version) if reg.version else "" for p, reg in nbo_registries.items()}
        all_ready = all(reg.is_ready() for reg in nbo_registries.values())
        return nbo_pb2.HealthResponse(
            status="ok" if all_ready else "partial",
            model_versions=versions,
        )


def start_grpc_server(port: int = 50051):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    churn_pb2_grpc.add_ChurnPredictionServiceServicer_to_server(
        ChurnPredictionServicer(), server,
    )
    nbo_pb2_grpc.add_NBOPredictionServiceServicer_to_server(
        NBOPredictionServicer(), server,
    )
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logger.info("gRPC server đã khởi động trên port %s", port)
    return server
