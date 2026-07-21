from typing import Dict, Optional

from pydantic import BaseModel


class NBOPredictRequest(BaseModel):
    customer_id: int


class NBOPredictResponse(BaseModel):
    customer_id: int
    # Sản phẩm được đề xuất tiếp theo - None nếu khách đã có đủ cả 3 sản phẩm
    recommended_product: Optional[str] = None
    recommended_score: Optional[float] = None
    # Điểm propensity cho từng sản phẩm khách CHƯA có (chỉ tính sản phẩm chưa sở hữu)
    scores: Dict[str, float]
    already_has: Dict[str, bool]
    model_versions: Dict[str, str]
