"""
Tra cứu đặc trưng (feature) cho Next-Best-Offer (NBO) - lấy trực tiếp từ
Trino tại thời điểm request. Một khách hàng chỉ cần fetch 1 lần, sau đó
mỗi sản phẩm (credit_card/savings/loan) tự chọn ra tập cột phù hợp từ
cùng 1 DataFrame (qua get_product_feature_columns).

Danh sách đặc trưng và PRODUCT_CONFIG import từ feature_definitions.nbo
(feature store nhẹ, single source of truth dùng chung với
code_etl/ml/nbo/train.py) - xem module đó để biết lý do loại trừ leakage
theo từng sản phẩm.
"""

import os
from typing import Optional

import pandas as pd
import trino
from feature_definitions import nbo as nf

TRINO_HOST = os.environ.get("TRINO_INTERNAL_HOST", "trino")
TRINO_PORT = int(os.environ.get("TRINO_INTERNAL_PORT", "8080"))

PRODUCT_CONFIG = nf.PRODUCT_CONFIG
get_product_feature_columns = nf.get_product_feature_columns


def _get_connection():
    return trino.dbapi.connect(
        host=TRINO_HOST, port=TRINO_PORT, user="ml_serving", catalog="lakehouse",
    )


def fetch_customer_base_features(customer_id: int) -> Optional[pd.DataFrame]:
    conn = _get_connection()
    try:
        df = pd.read_sql(nf.serving_query(customer_id), conn)
    finally:
        conn.close()
    if df.empty:
        return None
    return df
