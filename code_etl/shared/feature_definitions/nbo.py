"""
Feature Store nhẹ (lightweight) - định nghĩa DUY NHẤT cho feature set của
Next-Best-Offer (NBO), dùng chung giữa training (code_etl/ml/nbo/train.py)
và serving (serving_api/app/models/nbo/features.py).

"""

BASE_NUMERIC_FEATURES = [
    "age", "total_accounts", "total_cards", "total_loans",
    "has_credit_card", "has_savings", "has_loan",
    "total_deposit_balance", "total_loan_outstanding", "aum_total", "net_worth",
    "interaction_count_90d",
    "acct_txn_count_30d", "acct_txn_amount_30d",
    "acct_credit_count_30d", "acct_debit_count_30d",
    "acct_credit_amount_30d", "acct_debit_amount_30d",
    "cnt_casa_active", "cnt_td_active", "cnt_deposits", "cnt_deposits_active",
    "cnt_loans", "cnt_loans_active",
]
BASE_CATEGORICAL_FEATURES = ["gender", "customer_segment", "kyc_status", "aum_bucket"]

# label_col: cột nhãn (has_credit_card/has_savings/has_loan trong mart_customer_360)
# exclude: cột phải loại khỏi feature vì tính trực tiếp từ chính sản phẩm đang dự đoán
PRODUCT_CONFIG = {
    "credit_card": {
        "label_col": "has_credit_card",
        "exclude": {"total_cards"},
        "registered_model_name": "nbo_credit_card_model",
    },
    "savings": {
        "label_col": "has_savings",
        # total_accounts = cnt_casa_active + cnt_td_active; nếu giữ cả
        # total_accounts và cnt_casa_active, model có thể suy ngược ra
        # cnt_td_active bằng phép trừ tuyến tính -> phải loại total_accounts.
        "exclude": {
            "cnt_deposits", "cnt_deposits_active", "cnt_td_active",
            "total_deposit_balance", "total_accounts",
        },
        "registered_model_name": "nbo_savings_model",
    },
    "loan": {
        "label_col": "has_loan",
        "exclude": {"total_loans", "cnt_loans", "cnt_loans_active", "total_loan_outstanding"},
        "registered_model_name": "nbo_loan_model",
    },
}

_BASE_SELECT = """
    m.customer_id, m.age, m.gender, m.customer_segment, m.kyc_status,
    m.total_accounts, m.total_cards, m.total_loans,
    m.has_credit_card, m.has_savings, m.has_loan,
    m.total_deposit_balance, m.total_loan_outstanding, m.aum_total, m.aum_bucket,
    m.interaction_count_90d,
    t.acct_txn_count_30d, t.acct_txn_amount_30d,
    t.acct_credit_count_30d, t.acct_debit_count_30d,
    t.acct_credit_amount_30d, t.acct_debit_amount_30d,
    p.cnt_casa_active, p.cnt_td_active, p.cnt_deposits, p.cnt_deposits_active,
    p.cnt_loans, p.cnt_loans_active,
    b.net_worth
"""

_BASE_FROM = """
    FROM gold.mart_customer_360 m
    JOIN gold.customer_transaction_summary t
        ON m.customer_id = t.customer_id AND t.cob_dt = m.cob_dt
    JOIN gold.customer_product_summary p
        ON m.customer_id = p.customer_id AND p.cob_dt = m.cob_dt
    JOIN gold.customer_balance_summary b
        ON m.customer_id = b.customer_id AND b.cob_dt = m.cob_dt
"""


def get_product_feature_columns(product: str) -> tuple:
    """Trả về (numeric_features, categorical_features) cho 1 sản phẩm,
    đã loại trừ các cột leak riêng của sản phẩm đó."""
    config = PRODUCT_CONFIG[product]
    numeric_features = [
        c for c in BASE_NUMERIC_FEATURES
        if c not in config["exclude"] and c != config["label_col"]
    ]
    return numeric_features, BASE_CATEGORICAL_FEATURES


def training_query(cob_dt: str) -> str:
    """
    Query cho toàn bộ khách hàng tại 1 cob_dt - dùng để train.
    Nhãn has_credit_card/has_savings/has_loan đã có sẵn trong _BASE_SELECT
    (dùng làm feature cho 2 sản phẩm còn lại, và làm nhãn cho chính sản
    phẩm đó - việc chọn cột nào là feature/nhãn xử lý ở tầng pandas qua
    get_product_feature_columns(), không cần SELECT lặp lại ở đây).
    """
    return f"""
        SELECT {_BASE_SELECT}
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
