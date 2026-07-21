"""
Client cho MLflow Model Registry - load model đang gán alias "production".
Hỗ trợ nhiều model đồng thời (churn, 3 model NBO) qua nhiều instance
ModelRegistry độc lập.

Bước "deploy" của MLOps flow: sau khi train.py promote 1 version lên alias
"production", Serving API sẽ tự động lấy model mới qua:
  - background thread reload định kỳ (MODEL_RELOAD_INTERVAL_SECONDS)
  - hoặc gọi thủ công POST /model/reload (Airflow DAG gọi ngay sau khi promote)
"""

import logging
import os
import threading
import time

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

logger = logging.getLogger("model_loader")

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
RELOAD_INTERVAL_SECONDS = int(os.environ.get("MODEL_RELOAD_INTERVAL_SECONDS", "300"))

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


class ModelRegistry:
    def __init__(self, model_name: str, alias: str = "production") -> None:
        self.model_name = model_name
        self.alias = alias
        self._model = None
        self._version = None
        self._lock = threading.Lock()

    def load(self) -> bool:
        """Trả về True nếu vừa load 1 version mới (khác version đang giữ)."""
        client = MlflowClient()
        try:
            mv = client.get_model_version_by_alias(self.model_name, self.alias)
        except Exception as e:
            logger.warning("[%s] Không tìm thấy model tại alias '%s': %s", self.model_name, self.alias, e)
            return False

        if self._version == mv.version:
            return False

        model_uri = f"models:/{self.model_name}@{self.alias}"
        model = mlflow.sklearn.load_model(model_uri)
        with self._lock:
            self._model = model
            self._version = mv.version
        logger.info("Đã load %s version=%s (alias=%s)", self.model_name, mv.version, self.alias)
        return True

    @property
    def model(self):
        with self._lock:
            return self._model

    @property
    def version(self):
        with self._lock:
            return self._version

    def is_ready(self) -> bool:
        return self.model is not None


CHURN_MODEL_NAME = os.environ.get("CHURN_MODEL_NAME", "churn_prediction_model")
NBO_PRODUCTS = ["credit_card", "savings", "loan"]
NBO_MODEL_NAMES = {
    "credit_card": os.environ.get("NBO_CREDIT_CARD_MODEL_NAME", "nbo_credit_card_model"),
    "savings": os.environ.get("NBO_SAVINGS_MODEL_NAME", "nbo_savings_model"),
    "loan": os.environ.get("NBO_LOAN_MODEL_NAME", "nbo_loan_model"),
}

churn_registry = ModelRegistry(CHURN_MODEL_NAME)
nbo_registries = {product: ModelRegistry(name) for product, name in NBO_MODEL_NAMES.items()}

ALL_REGISTRIES = [churn_registry, *nbo_registries.values()]


def start_background_reloader() -> None:
    def _loop():
        while True:
            time.sleep(RELOAD_INTERVAL_SECONDS)
            for reg in ALL_REGISTRIES:
                try:
                    reg.load()
                except Exception as e:
                    logger.error("[%s] Reload model thất bại: %s", reg.model_name, e)

    threading.Thread(target=_loop, daemon=True).start()


def reload_all() -> dict:
    result = {}
    for reg in ALL_REGISTRIES:
        try:
            reloaded = reg.load()
        except Exception as e:
            logger.error("[%s] Reload model thất bại: %s", reg.model_name, e)
            reloaded = False
        result[reg.model_name] = {"reloaded": reloaded, "version": reg.version}
    return result
