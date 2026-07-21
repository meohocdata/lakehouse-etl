"""
CSR Profile Lookup - expose gold.mart_customer_360 (bản đã mask PII) cho
công cụ CSR/RM tra cứu hồ sơ khách hàng khi đang nói chuyện qua điện thoại.

Nguồn: lakehouse.sandbox.mart_customer_360_masked (được sinh bởi
ops_pii_masking_daily_dag qua code_etl/shared/ops/pii_masking.py) - KHÔNG
bao giờ query trực tiếp lakehouse.gold.mart_customer_360 (bản đầy đủ PII)
từ endpoint này.
"""

import os
from typing import Optional

import trino

TRINO_HOST = os.environ.get("TRINO_INTERNAL_HOST", "trino")
TRINO_PORT = int(os.environ.get("TRINO_INTERNAL_PORT", "8080"))

QUERY_TEMPLATE = """
SELECT
    customer_id, full_name_masked, age, gender, primary_branch_code,
    customer_segment, kyc_status, register_date,
    total_accounts, total_cards, total_loans,
    has_credit_card, has_savings, has_loan,
    total_deposit_balance, total_loan_outstanding, aum_total, aum_bucket,
    txn_count_30d, txn_amount_30d, last_txn_date, days_since_last_txn, primary_channel,
    interaction_count_90d, last_interaction_date,
    rfm_recency_score, rfm_frequency_score, rfm_monetary_score, rfm_segment,
    churn_flag, cross_sell_credit_card_flag,
    cob_dt
FROM lakehouse.sandbox.mart_customer_360_masked
WHERE customer_id = {customer_id}
  AND cob_dt = (SELECT MAX(cob_dt) FROM lakehouse.sandbox.mart_customer_360_masked)
"""


def _get_connection():
    return trino.dbapi.connect(
        host=TRINO_HOST, port=TRINO_PORT, user="csr_api", catalog="lakehouse",
    )


def fetch_customer_profile(customer_id: int) -> Optional[dict]:
    conn = _get_connection()
    try:
        cur = conn.cursor()
        cur.execute(QUERY_TEMPLATE.format(customer_id=int(customer_id)))
        row = cur.fetchone()
        if row is None:
            return None
        columns = [desc[0] for desc in cur.description]
        return dict(zip(columns, row))
    finally:
        conn.close()
