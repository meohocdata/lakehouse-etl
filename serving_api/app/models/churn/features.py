"""
Tra cứu đặc trưng (feature) cho model Churn Prediction - lấy trực tiếp từ
Trino tại thời điểm request (online feature lookup, không phải batch).

Danh sách đặc trưng import từ feature_definitions.churn (feature store
nhẹ, single source of truth dùng chung với code_etl/ml/churn/train.py) -
xem module đó để biết lý do loại trừ các đặc trưng liên quan tới hành vi
giao dịch gần đây (leakage với nhãn churn_flag).
"""

import os
from typing import Optional

import pandas as pd
import trino
from feature_definitions import churn as cf

TRINO_HOST = os.environ.get("TRINO_INTERNAL_HOST", "trino")
TRINO_PORT = int(os.environ.get("TRINO_INTERNAL_PORT", "8080"))

FEATURE_COLUMNS = cf.FEATURE_COLUMNS


def _get_connection():
    return trino.dbapi.connect(
        host=TRINO_HOST, port=TRINO_PORT, user="ml_serving", catalog="lakehouse",
    )


def fetch_customer_features(customer_id: int) -> Optional[pd.DataFrame]:
    conn = _get_connection()
    try:
        df = pd.read_sql(cf.serving_query(customer_id), conn)
    finally:
        conn.close()
    if df.empty:
        return None
    return df
