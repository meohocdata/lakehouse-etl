"""
Ops DAG - NBO (Next-Best-Offer) Continuous Training.
Chạy hàng tuần, Chủ nhật 04:00 giờ Asia/Ho_Chi_Minh - lệch giờ với
ops_ml_churn_retrain_dag để tránh tranh chấp tài nguyên Trino/MLflow.

MLOps flow (train - version - deploy - monitor) cho 3 sản phẩm song song:
  1. Chờ gold_mart360_dag + gold_segmentation_dag hoàn tất.
  2. Train song song 3 model propensity độc lập (credit_card, savings,
     loan) - mỗi model là 1 task trong TaskGroup, gọi
     code_etl/ml/nbo/train.py --product <tên>.
  3. Mỗi model tự register vào MLflow Model Registry riêng
     (nbo_credit_card_model / nbo_savings_model / nbo_loan_model) và tự
     promote alias "production" nếu tốt hơn bản hiện tại.
  4. Sau khi cả 3 xong, gọi Serving API POST /model/reload 1 lần để áp
     dụng toàn bộ model mới (deploy step).

Nếu 1 candidate không tốt hơn production hiện tại, DAG vẫn "success" - chỉ
sản phẩm đó không có deploy mới, 2 sản phẩm còn lại không bị ảnh hưởng vì
train.py xử lý độc lập theo từng sản phẩm.
"""

from datetime import timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.providers.common.sql.sensors.sql import SqlSensor
from airflow.utils.task_group import TaskGroup
import pendulum
import requests

from etl_flag import make_start_flag_task, make_end_flag_task

DAG_ID           = "ops_ml_nbo_retrain_dag"
POSTGRES_CONN_ID = "postgres-etl"
COB_DT           = "2025-12-31"
APPLICATION_PATH = "/opt/project/code_etl/ml/nbo/train.py"
SERVING_API_URL  = "http://serving-api:8000"
PRODUCTS         = ["credit_card", "savings", "loan"]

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
    description="Weekly NBO retrain (3 sản phẩm song song) - train/version/promote/deploy",
    schedule_interval="0 4 * * 0",   # Chủ nhật 04:00 giờ VN
    catchup=False,
    max_active_runs=1,   # tránh 2 run chạy song song (vd unpause + trigger thủ công) gây quá tải CPU
    max_active_tasks=4,
    tags=["ops", "ml", "mlops", "nbo", "cross-sell"],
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

with TaskGroup("train_nbo_products", dag=dag) as train_nbo_products:
    for product in PRODUCTS:
        BashOperator(
            task_id=f"train_{product}",
            bash_command=f"python {APPLICATION_PATH} --cob_dt {COB_DT} --product {product}",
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

[wait_gold_360, wait_gold_segmentation] >> start >> train_nbo_products >> deploy_to_serving_api >> end
