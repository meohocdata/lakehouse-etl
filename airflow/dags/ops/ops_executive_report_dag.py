"""
Ops DAG - Executive Report (weekly, Thứ 2 06:00 Asia/Ho_Chi_Minh).
Sinh báo cáo Excel + PDF từ Gold Layer, upload lên MinIO tại s3a://lakehouse/reports/{cob_dt}/.
"""

from datetime import timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.providers.common.sql.sensors.sql import SqlSensor
import pendulum

from etl_flag import make_start_flag_task, make_end_flag_task

DAG_ID           = "ops_executive_report_dag"
POSTGRES_CONN_ID = "postgres-etl"
COB_DT           = "2025-12-31"
APPLICATION_PATH = "/opt/project/code_etl/shared/ops/executive_report.py"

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
    description="Weekly executive report (Excel + PDF) - export lên MinIO reports/",
    schedule_interval="0 6 * * 1",   # Thứ 2 hàng tuần, 06:00 giờ VN
    catchup=False,
    max_active_runs=1,   # tránh 2 run chạy song song (vd unpause + trigger thủ công) gây quá tải CPU
    max_active_tasks=1,
    tags=["ops", "report", "bi"],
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

generate_report = BashOperator(
    task_id="generate_executive_report",
    bash_command=f"python {APPLICATION_PATH} --cob_dt {COB_DT}",
    dag=dag,
)

end = make_end_flag_task("end", DAG_ID, "ops", dag, cob_dt=COB_DT)

[wait_gold_360, wait_gold_segmentation] >> start >> generate_report >> end
