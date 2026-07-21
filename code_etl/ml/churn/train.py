"""
Churn Prediction - Training Job
--------------------------------
Train + đánh giá 2 candidate model (Logistic Regression, XGBoost) trên
feature từ gold.mart_customer_360 + gold.customer_transaction_summary +
gold.customer_balance_summary.

Không dùng Spark - chỉ query nhẹ qua Trino, train bằng scikit-learn/xgboost.

Quy trình (continuous training pattern):
  1. Fetch dataset từ Trino cho 1 cob_dt
  2. Train 2 candidate, log params/metrics/model vào MLflow (experiment "churn_prediction")
  3. Chọn candidate tốt nhất theo PR-AUC (average precision) - phù hợp với label rất mất cân bằng
  4. Register model mới vào MLflow Model Registry ("churn_prediction_model")
  5. So sánh với model đang gán alias "production" hiện tại:
       - Nếu tốt hơn (hoặc chưa có production) -> gán alias "production" cho version mới
       - Nếu không tốt hơn -> giữ nguyên production, version mới nằm ở registry không alias

Lưu ý dữ liệu: label churn_flag rất mất cân bằng (~0.3% positive trong data demo),
nên dùng class_weight='balanced' (LogisticRegression) / scale_pos_weight (XGBoost),
và đánh giá bằng PR-AUC/recall/precision thay vì accuracy.

Feature set (danh sách cột, quy tắc loại trừ leakage) được định nghĩa
DUY NHẤT tại code_etl/shared/feature_definitions/churn.py, dùng chung
với serving_api để tránh 2 nơi định nghĩa bị lệch nhau (xem chi tiết
trong module đó).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import trino
import xgboost as xgb
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))
from feature_definitions import churn as cf  # noqa: E402

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger("churn_train")

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "churn_prediction"
REGISTERED_MODEL_NAME = "churn_prediction_model"
PROMOTION_METRIC = "pr_auc"

TRINO_HOST = os.environ.get("TRINO_INTERNAL_HOST", "trino")
TRINO_PORT = int(os.environ.get("TRINO_INTERNAL_PORT", "8080"))


def fetch_dataset(cob_dt: str) -> pd.DataFrame:
    conn = trino.dbapi.connect(
        host=TRINO_HOST, port=TRINO_PORT, user="ml_train", catalog="lakehouse",
    )
    logger.info("Đang tải dữ liệu training cho cob_dt=%s", cob_dt)
    df = pd.read_sql(cf.training_query(cob_dt), conn)
    conn.close()
    logger.info("Đã tải %d dòng, tỷ lệ positive=%.4f%%", len(df), 100 * df[cf.LABEL_COL].mean())
    return df


def build_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), cf.NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cf.CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
    }


def run(cob_dt: str) -> tuple[int, float, bool]:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = fetch_dataset(cob_dt)
    X = df[cf.FEATURE_COLUMNS]
    y = df[cf.LABEL_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42,
    )

    neg_pos_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "xgboost": xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            scale_pos_weight=neg_pos_ratio, eval_metric="aucpr",
        ),
    }

    best_run_id, best_metric, best_model_name = None, -1.0, None
    for name, model in candidates.items():
        with mlflow.start_run(run_name=f"{name}_{cob_dt}") as run_ctx:
            pipeline = build_pipeline(model)
            pipeline.fit(X_train, y_train)
            metrics = evaluate(pipeline, X_test, y_test)

            mlflow.log_param("model_type", name)
            mlflow.log_param("cob_dt", cob_dt)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_param("positive_rate_train", float(y_train.mean()))
            for k, v in metrics.items():
                mlflow.log_metric(k, v)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            logger.info("[%s] metrics=%s", name, metrics)
            if metrics[PROMOTION_METRIC] > best_metric:
                best_metric = metrics[PROMOTION_METRIC]
                best_run_id = run_ctx.info.run_id
                best_model_name = name

    logger.info(
        "Model tốt nhất: %s (run_id=%s, %s=%.4f)",
        best_model_name, best_run_id, PROMOTION_METRIC, best_metric,
    )

    client = MlflowClient()
    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    version = mv.version
    logger.info("Đã đăng ký version %s", version)

    promote = True
    try:
        prod_version = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "production")
        prod_run = client.get_run(prod_version.run_id)
        prod_metric = prod_run.data.metrics.get(PROMOTION_METRIC, -1)
        promote = best_metric > prod_metric
        logger.info(
            "Production hiện tại %s=%.4f so với candidate %.4f -> promote=%s",
            PROMOTION_METRIC, prod_metric, best_metric, promote,
        )
    except Exception:
        logger.info("Chưa có model production - promote version đầu tiên")

    if promote:
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "production", version)
        logger.info("Đã promote version %s lên alias 'production'", version)
    else:
        logger.info("Candidate không tốt hơn production - version %s giữ nguyên chưa promote", version)

    return version, best_metric, promote


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Churn Prediction Training Job")
    parser.add_argument("--cob_dt", required=True, help="Ngày xử lý YYYY-MM-DD")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    run(args.cob_dt)


if __name__ == "__main__":
    main()
