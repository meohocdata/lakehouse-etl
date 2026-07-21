from datetime import date, datetime
from typing import Dict, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    churn_model_version: Optional[str] = None
    nbo_model_versions: Dict[str, Optional[str]] = {}


class CustomerProfileResponse(BaseModel):
    customer_id: int
    full_name_masked: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    primary_branch_code: Optional[str] = None
    customer_segment: Optional[str] = None
    kyc_status: Optional[str] = None
    register_date: Optional[date] = None

    total_accounts: Optional[int] = None
    total_cards: Optional[int] = None
    total_loans: Optional[int] = None
    has_credit_card: Optional[int] = None
    has_savings: Optional[int] = None
    has_loan: Optional[int] = None

    total_deposit_balance: Optional[float] = None
    total_loan_outstanding: Optional[float] = None
    aum_total: Optional[float] = None
    aum_bucket: Optional[str] = None

    txn_count_30d: Optional[int] = None
    txn_amount_30d: Optional[float] = None
    last_txn_date: Optional[datetime] = None
    days_since_last_txn: Optional[int] = None
    primary_channel: Optional[str] = None

    interaction_count_90d: Optional[int] = None
    last_interaction_date: Optional[datetime] = None

    rfm_recency_score: Optional[int] = None
    rfm_frequency_score: Optional[int] = None
    rfm_monetary_score: Optional[int] = None
    rfm_segment: Optional[str] = None

    churn_flag: Optional[int] = None
    cross_sell_credit_card_flag: Optional[int] = None

    cob_dt: Optional[date] = None
