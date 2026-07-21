"""
Gold layer DAG - risk_analytics: rủi ro danh mục vay và giá trị khách hàng.

Bảng được tạo:
  - loan_portfolio_risk_summary: NPL ratio và delinquency theo chi nhánh
  - customer_clv_summary: Historical CLV ước tính theo khách hàng

Luồng thực thi:
  1. dag_start ghi cờ R
  2. Kiểm tra silver_all_dag (cho loan_portfolio_risk_summary)
     và gold_mart360_dag (cho customer_clv_summary) đã hoàn thành
  3. Chạy song song 2 job
  4. dag_end ghi cờ S
"""

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator
from airflow.providers.common.sql.sensors.sql import SqlSensor
from airflow.utils.task_group import TaskGroup

from etl_flag import make_start_flag_task, make_end_flag_task

# ─── Constants ────────────────────────────────────────────────────────────────
DAG_ID           = "gold_risk_analytics_dag"
DATA_COB_DT      = "2025-12-31"   # ngày cuối của đợt data fake - cập nhật khi re-gen
POSTGRES_CONN_ID = "postgres-etl"
SPARK_CONN_ID    = "spark_default"
GOLD_BASE        = "/opt/project/code_etl/gold"
GOLD_BASE_JOB    = f"{GOLD_BASE}/base_job"
GOLD_RISK        = f"{GOLD_BASE}/risk_analytics"

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "start_date": pendulum.datetime(2025, 12, 31, tz="Asia/Ho_Chi_Minh"),
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

SPARK_CONF = {
    "spark.driver.memory":   "512m",
    "spark.executor.memory": "768m",
    "spark.executor.cores":  "1",
}

# (table_name, config_file)
RISK_ANALYTICS_JOBS = [
    ("loan_portfolio_risk_summary", "loan_portfolio_risk_summary.yml"),
    ("customer_clv_summary",        "customer_clv_summary.yml"),
]


def _check_dag_flag_sql(upstream_dag_id: str) -> str:
    return (
        "SELECT 1 FROM opslakehouse.flag_job_etl "
        f"WHERE job_name = '{upstream_dag_id}' "
        "  AND status = 'S' "
        f"  AND cob_dt = DATE '{DATA_COB_DT}' "
        "LIMIT 1"
    )


# ─── DAG ──────────────────────────────────────────────────────────────────────
dag = DAG(
    DAG_ID,
    default_args=DEFAULT_ARGS,
    description="Gold risk_analytics - loan risk + CLV (manual build)",
    schedule_interval=None,   # trigger thủ công, giống các gold DAG khác
    catchup=False,
    max_active_runs=1,
    max_active_tasks=2,
    tags=["gold", "risk_analytics", "manual"],
)

# ── 1. Cờ DAG-level start ─────────────────────────────────────────────────────
dag_start = make_start_flag_task("dag_start", DAG_ID, "gold", dag, cob_dt=DATA_COB_DT)

# ── 2. Kiểm tra upstream đã hoàn thành ────────────────────────────────────────
# loan_portfolio_risk_summary chỉ cần silver.dim_loan (silver_all_dag)
# customer_clv_summary cần thêm gold.mart_customer_360 (gold_mart360_dag)
check_silver = SqlSensor(
    task_id="check_silver_all_dag",
    conn_id=POSTGRES_CONN_ID,
    sql=_check_dag_flag_sql("silver_all_dag"),
    poke_interval=30,
    timeout=1800,
    mode="reschedule",
    dag=dag,
)

check_gold_mart360 = SqlSensor(
    task_id="check_gold_mart360_dag",
    conn_id=POSTGRES_CONN_ID,
    sql=_check_dag_flag_sql("gold_mart360_dag"),
    poke_interval=30,
    timeout=1800,
    mode="reschedule",
    dag=dag,
)

# ── 3. Risk analytics jobs (song song) ────────────────────────────────────────
with TaskGroup("risk_analytics", dag=dag) as risk_analytics_group:
    for table_name, config_file in RISK_ANALYTICS_JOBS:
        SparkSubmitOperator(
            task_id=f"run_{table_name}",
            application=f"{GOLD_BASE_JOB}/gold_job.py",
            conn_id=SPARK_CONN_ID,
            conf=SPARK_CONF,
            application_args=[
                "--config", f"{GOLD_RISK}/{config_file}",
                "--cob_dt", DATA_COB_DT,
            ],
            verbose=True,
            dag=dag,
        )

# ── 4. Cờ DAG-level end ───────────────────────────────────────────────────────
dag_end = make_end_flag_task("dag_end", DAG_ID, "gold", dag, cob_dt=DATA_COB_DT)

# ─── Task dependencies ────────────────────────────────────────────────────────
dag_start >> [check_silver, check_gold_mart360] >> risk_analytics_group >> dag_end
