"""
Logic dự đoán dùng chung cho cả REST (main.py) và gRPC (grpc_server.py) -
tránh lặp code giữa 2 giao thức. Mỗi hàm ở đây chỉ raise
CustomerNotFoundError/ModelNotReadyError, việc dịch sang mã lỗi REST/gRPC
tương ứng do lớp gọi (main.py/grpc_server.py) tự xử lý.
"""

import logging

from app import monitoring
from app.model_loader import churn_registry, nbo_registries
from app.models.churn import features as churn_features
from app.models.nbo import features as nbo_features

logger = logging.getLogger("predict_logic")


class CustomerNotFoundError(Exception):
    pass


class ModelNotReadyError(Exception):
    pass


def tier_of(score: float) -> str:
    if score >= 0.7:
        return "HIGH"
    if score >= 0.4:
        return "MEDIUM"
    return "LOW"


def predict_churn(customer_id: int) -> dict:
    if not churn_registry.is_ready():
        raise ModelNotReadyError("Model churn chưa sẵn sàng")

    df = churn_features.fetch_customer_features(customer_id)
    if df is None:
        raise CustomerNotFoundError(f"Không tìm thấy customer_id {customer_id}")

    X = df[churn_features.FEATURE_COLUMNS]
    proba = float(churn_registry.model.predict_proba(X)[:, 1][0])
    risk_level = tier_of(proba)

    monitoring.log_prediction(
        model_name=churn_registry.model_name,
        model_version=str(churn_registry.version),
        customer_id=customer_id,
        score=proba,
        label=risk_level,
    )

    return {
        "customer_id": customer_id,
        "churn_probability": round(proba, 4),
        "risk_level": risk_level,
        "model_version": str(churn_registry.version),
    }


def predict_nbo(customer_id: int) -> dict:
    df = nbo_features.fetch_customer_base_features(customer_id)
    if df is None:
        raise CustomerNotFoundError(f"Không tìm thấy customer_id {customer_id}")

    scores: dict = {}
    already_has: dict = {}
    model_versions: dict = {}

    for product, registry in nbo_registries.items():
        label_col = nbo_features.PRODUCT_CONFIG[product]["label_col"]
        owns_product = bool(df[label_col].iloc[0])
        already_has[product] = owns_product
        model_versions[product] = str(registry.version) if registry.version else ""

        if owns_product or not registry.is_ready():
            continue

        numeric_features, categorical_features = nbo_features.get_product_feature_columns(product)
        X = df[numeric_features + categorical_features]
        proba = float(registry.model.predict_proba(X)[:, 1][0])
        scores[product] = round(proba, 4)

    recommended_product = None
    recommended_score = None
    if scores:
        recommended_product = max(scores, key=scores.get)
        recommended_score = scores[recommended_product]
        monitoring.log_prediction(
            model_name="nbo_ensemble",
            model_version=model_versions.get(recommended_product, ""),
            customer_id=customer_id,
            score=recommended_score,
            label=recommended_product,
        )

    return {
        "customer_id": customer_id,
        "recommended_product": recommended_product,
        "recommended_score": recommended_score,
        "scores": scores,
        "already_has": already_has,
        "model_versions": model_versions,
    }
