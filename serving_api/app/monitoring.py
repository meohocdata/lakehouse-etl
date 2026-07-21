"""
Bước "monitor" của MLOps flow:
  - Log mọi prediction vào Postgres (opslakehouse.model_prediction_log) để
    theo dõi model drift / khối lượng request theo thời gian
  - Expose /metrics dạng Prometheus (số request theo nhãn dự đoán, latency,
    phân bố điểm dự đoán) để cắm vào Grafana/Prometheus sau này

Schema bảng dùng chung cho mọi model (churn, NBO...) qua 2 cột tổng quát:
prediction_score (điểm dự đoán 0-1) và prediction_label (nhãn phân loại,
vd HIGH/MEDIUM/LOW hoặc tên sản phẩm được đề xuất).
"""

import logging
import os

import psycopg2
from prometheus_client import Counter, Histogram

logger = logging.getLogger("monitoring")

PREDICTION_REQUESTS = Counter(
    "model_prediction_requests_total",
    "Tổng số request prediction",
    ["model_name", "prediction_label"],
)
PREDICTION_LATENCY = Histogram(
    "model_prediction_latency_seconds",
    "Độ trễ xử lý 1 request prediction",
    ["model_name"],
)
PREDICTION_SCORE = Histogram(
    "model_prediction_score",
    "Phân bố điểm dự đoán (0-1)",
    ["model_name"],
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

PG_HOST = os.environ.get("POSTGRES_HOST", "postgres")
PG_PORT = int(os.environ.get("POSTGRES_PORT", "5432"))
PG_USER = os.environ.get("POSTGRES_USER")
PG_PASSWORD = os.environ.get("POSTGRES_PASSWORD")
PG_DB = os.environ.get("POSTGRES_DB")

_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS opslakehouse.model_prediction_log (
    id BIGSERIAL PRIMARY KEY,
    model_name VARCHAR(100),
    model_version VARCHAR(20),
    customer_id BIGINT,
    prediction_score DOUBLE PRECISION,
    prediction_label VARCHAR(50),
    requested_at TIMESTAMP DEFAULT (NOW() AT TIME ZONE 'Asia/Ho_Chi_Minh')
)
"""


def _get_connection():
    return psycopg2.connect(
        host=PG_HOST, port=PG_PORT, user=PG_USER, password=PG_PASSWORD, dbname=PG_DB,
    )


def ensure_table() -> None:
    conn = _get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(_TABLE_DDL)
        conn.commit()
    finally:
        conn.close()


def log_prediction(
    model_name: str, model_version: str, customer_id: int,
    score: float, label: str,
) -> None:
    try:
        conn = _get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO opslakehouse.model_prediction_log "
                    "(model_name, model_version, customer_id, prediction_score, prediction_label) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (model_name, model_version, customer_id, score, label),
                )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        logger.warning("Ghi log prediction vào Postgres thất bại: %s", e)

    PREDICTION_REQUESTS.labels(model_name=model_name, prediction_label=label).inc()
    PREDICTION_SCORE.labels(model_name=model_name).observe(score)
