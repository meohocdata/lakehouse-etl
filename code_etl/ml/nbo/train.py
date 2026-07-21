"""
Next-Best-Offer (NBO) Propensity - Training Job
--------------------------------------------------
Next-Best-Offer = so sánh điểm propensity của 3 sản phẩm cho từng
khách, chọn sản phẩm khách CHƯA có và có điểm cao nhất (logic ranking
nằm ở Serving API, không nằm trong training job này - mỗi sản phẩm
là 1 model độc lập).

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
from feature_definitions import nbo as nf  # noqa: E402

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger("nbo_train")

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "nbo_propensity"
PROMOTION_METRIC = "pr_auc"

TRINO_HOST = os.environ.get("TRINO_INTERNAL_HOST", "trino")
TRINO_PORT = int(os.environ.get("TRINO_INTERNAL_PORT", "8080"))

PRODUCT_CONFIG = nf.PRODUCT_CONFIG


def fetch_dataset(cob_dt: str) -> pd.DataFrame:
    conn = trino.dbapi.connect(
        host=TRINO_HOST, port=TRINO_PORT, user="ml_train", catalog="lakehouse",
    )
    logger.info("Đang tải dữ liệu training cho cob_dt=%s", cob_dt)
    df = pd.read_sql(nf.training_query(cob_dt), conn)
    conn.close()
    return df


def build_pipeline(model, numeric_features: list, categorical_features: list) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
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


def run(cob_dt: str, product: str) -> tuple[int, float, bool]:
    if product not in PRODUCT_CONFIG:
        raise ValueError(f"product phải thuộc {list(PRODUCT_CONFIG)}, nhận được '{product}'")

    config = PRODUCT_CONFIG[product]
    label_col = config["label_col"]
    registered_model_name = config["registered_model_name"]
    numeric_features, categorical_features = nf.get_product_feature_columns(product)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = fetch_dataset(cob_dt)
    logger.info(
        "[%s] Đã tải %d dòng, tỷ lệ positive=%.2f%%",
        product, len(df), 100 * df[label_col].mean(),
    )

    X = df[numeric_features + categorical_features]
    y = df[label_col]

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
        with mlflow.start_run(run_name=f"{product}_{name}_{cob_dt}") as run_ctx:
            pipeline = build_pipeline(model, numeric_features, categorical_features)
            pipeline.fit(X_train, y_train)
            metrics = evaluate(pipeline, X_test, y_test)

            mlflow.log_param("product", product)
            mlflow.log_param("model_type", name)
            mlflow.log_param("cob_dt", cob_dt)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_param("positive_rate_train", float(y_train.mean()))
            for k, v in metrics.items():
                mlflow.log_metric(k, v)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            logger.info("[%s/%s] metrics=%s", product, name, metrics)
            if metrics[PROMOTION_METRIC] > best_metric:
                best_metric = metrics[PROMOTION_METRIC]
                best_run_id = run_ctx.info.run_id
                best_model_name = name

    logger.info(
        "[%s] Model tốt nhất: %s (run_id=%s, %s=%.4f)",
        product, best_model_name, best_run_id, PROMOTION_METRIC, best_metric,
    )

    client = MlflowClient()
    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri, registered_model_name)
    version = mv.version
    logger.info("[%s] Đã đăng ký version %s", product, version)

    promote = True
    try:
        prod_version = client.get_model_version_by_alias(registered_model_name, "production")
        prod_run = client.get_run(prod_version.run_id)
        prod_metric = prod_run.data.metrics.get(PROMOTION_METRIC, -1)
        promote = best_metric > prod_metric
        logger.info(
            "[%s] Production hiện tại %s=%.4f so với candidate %.4f -> promote=%s",
            product, PROMOTION_METRIC, prod_metric, best_metric, promote,
        )
    except Exception:
        logger.info("[%s] Chưa có model production - promote version đầu tiên", product)

    if promote:
        client.set_registered_model_alias(registered_model_name, "production", version)
        logger.info("[%s] Đã promote version %s lên alias 'production'", product, version)
    else:
        logger.info("[%s] Candidate không tốt hơn production - version %s giữ nguyên chưa promote", product, version)

    return version, best_metric, promote


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NBO Propensity Training Job")
    parser.add_argument("--cob_dt", required=True, help="Ngày xử lý YYYY-MM-DD")
    parser.add_argument("--product", required=True, choices=list(PRODUCT_CONFIG), help="Sản phẩm cần train")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    run(args.cob_dt, args.product)


if __name__ == "__main__":
    main()
