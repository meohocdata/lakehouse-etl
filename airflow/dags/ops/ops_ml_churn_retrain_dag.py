"""
Ops DAG - Churn Model Continuous Training (weekly, Chủ nhật 03:00 Asia/Ho_Chi_Minh).

MLOps flow (train - version - deploy - monitor):
  1. Chờ gold_mart360_dag + gold_segmentation_dag hoàn tất
  2. Train 2 candidate model (Logistic Regression, XGBoost), log vào MLflow
  3. Register version mới vào MLflow Model Registry
  4. Nếu metric (PR-AUC) tốt hơn version đang ở alias "production" -> promote
  5. Gọi Serving API POST /model/reload để áp dụng model mới ngay (deploy step)

Nếu candidate không tốt hơn production hiện tại, DAG vẫn "success" (không phải lỗi) 
- chỉ là không có deploy mới, giữ nguyên model đang chạy.
"""

from datetime import timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.providers.common.sql.sensors.sql import SqlSensor
import pendulum
import requests

from etl_flag import make_start_flag_task, make_end_flag_task

DAG_ID           = "ops_ml_churn_retrain_dag"
POSTGRES_CONN_ID = "postgres-etl"
COB_DT           = "2025-12-31"
APPLICATION_PATH = "/opt/project/code_etl/ml/churn/train.py"
SERVING_API_URL  = "http://serving-api:8000"

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "start_date": pendulum.datetime(2025, 1, 1, tz="Asia/Ho_Chi_Minh"),
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

dag = DAG(
    DAG_ID,
    default_args=DEFAULT_ARGS,
    description="Weekly churn model retrain - train/version/promote/deploy",
    schedule_interval="0 3 * * 0",   # Chủ nhật 03:00 giờ VN
    catchup=False,
    max_active_runs=1,   # tránh 2 run chạy song song (vd unpause + trigger thủ công) gây quá tải CPU
    max_active_tasks=1,
    tags=["ops", "ml", "mlops", "churn"],
)


def _check_dag_flag_sql(upstream_dag_id: str) -> str:
    return (
        "SELECT 1 FROM opslakehouse.flag_job_etl "
        f"WHERE job_name = '{upstream_dag_id}' "
        "  AND status = 'S' "
        f"  AND cob_dt = DATE '{COB_DT}' "
        "LIMIT 1"
    )


wait_gold_360 = SqlSensor(
    task_id="wait_gold_mart360_dag",
    conn_id=POSTGRES_CONN_ID,
    sql=_check_dag_flag_sql("gold_mart360_dag"),
    poke_interval=60,
    timeout=3600,
    mode="reschedule",
    dag=dag,
)

wait_gold_segmentation = SqlSensor(
    task_id="wait_gold_segmentation_dag",
    conn_id=POSTGRES_CONN_ID,
    sql=_check_dag_flag_sql("gold_segmentation_dag"),
    poke_interval=60,
    timeout=3600,
    mode="reschedule",
    dag=dag,
)

start = make_start_flag_task("start", DAG_ID, "ops", dag, cob_dt=COB_DT)

train_and_register = BashOperator(
    task_id="train_and_register_model",
    bash_command=f"python {APPLICATION_PATH} --cob_dt {COB_DT}",
    dag=dag,
)


def _reload_serving_api() -> None:
    resp = requests.post(f"{SERVING_API_URL}/model/reload", timeout=30)
    resp.raise_for_status()
    print("Serving API reload response:", resp.json())


deploy_to_serving_api = PythonOperator(
    task_id="deploy_to_serving_api",
    python_callable=_reload_serving_api,
    dag=dag,
)

end = make_end_flag_task("end", DAG_ID, "ops", dag, cob_dt=COB_DT)

[wait_gold_360, wait_gold_segmentation] >> start >> train_and_register >> deploy_to_serving_api >> end
