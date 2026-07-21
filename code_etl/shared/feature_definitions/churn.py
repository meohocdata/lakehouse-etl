"""
Feature Store nhẹ (lightweight) - định nghĩa DUY NHẤT cho feature set của
Churn Prediction, dùng chung giữa training (code_etl/ml/churn/train.py) và
serving (serving_api/app/models/churn/features.py).

"""

NUMERIC_FEATURES = [
    "age", "total_accounts", "total_cards", "total_loans",
    "has_credit_card", "has_savings", "has_loan",
    "total_deposit_balance", "total_loan_outstanding", "aum_total",
    "interaction_count_90d", "net_worth",
]
CATEGORICAL_FEATURES = [
    "gender", "customer_segment", "kyc_status", "aum_bucket",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LABEL_COL = "churn_flag"

_BASE_SELECT = """
    m.customer_id, m.age, m.gender, m.customer_segment, m.kyc_status,
    m.total_accounts, m.total_cards, m.total_loans,
    m.has_credit_card, m.has_savings, m.has_loan,
    m.total_deposit_balance, m.total_loan_outstanding, m.aum_total, m.aum_bucket,
    m.interaction_count_90d,
    b.net_worth
"""

_BASE_FROM = """
    FROM gold.mart_customer_360 m
    JOIN gold.customer_balance_summary b
        ON m.customer_id = b.customer_id AND b.cob_dt = m.cob_dt
"""


def training_query(cob_dt: str) -> str:
    """Query cho toàn bộ khách hàng tại 1 cob_dt, kèm nhãn churn_flag - dùng để train."""
    return f"""
        SELECT {_BASE_SELECT}, m.{LABEL_COL}
        {_BASE_FROM}
        WHERE m.cob_dt = DATE '{cob_dt}'
    """


def serving_query(customer_id: int) -> str:
    """Query online cho 1 customer_id tại snapshot mới nhất - dùng lúc predict."""
    return f"""
        SELECT {_BASE_SELECT}
        {_BASE_FROM}
        WHERE m.customer_id = {int(customer_id)}
          AND m.cob_dt = (SELECT MAX(cob_dt) FROM gold.mart_customer_360)
    """
