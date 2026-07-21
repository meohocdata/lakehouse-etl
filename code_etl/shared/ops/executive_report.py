"""
Executive Report Job
---------------------
Sinh báo cáo Excel (multi-sheet, chi tiết) + PDF (tóm tắt KPI, cho leadership)
từ Gold Layer, upload lên MinIO tại s3a://lakehouse/reports/{cob_dt}/.

Không dùng Spark - chỉ query aggregate nhẹ qua Trino, build report bằng
pandas/openpyxl/reportlab, nên chạy như PythonOperator thay vì
SparkSubmitOperator.

Output:
  reports/{cob_dt}/executive_report_{cob_dt}.xlsx
  reports/{cob_dt}/executive_summary_{cob_dt}.pdf
"""

import argparse
import io
import logging
import os
import sys
from datetime import datetime

import boto3
import pandas as pd
import trino
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger("executive_report")

TRINO_HOST = os.environ.get("TRINO_INTERNAL_HOST", "trino")
TRINO_PORT = int(os.environ.get("TRINO_INTERNAL_PORT", "8080"))
TRINO_CATALOG = "lakehouse"

QUERIES = {
    "Portfolio_Overview": """
        SELECT
            rfm_segment,
            COUNT(*) AS customer_count,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 1) AS pct_of_total,
            ROUND(AVG(aum_total) / 1000000, 1) AS avg_aum_million,
            ROUND(SUM(aum_total) / 1000000000, 1) AS total_aum_billion,
            ROUND(AVG(txn_count_30d), 1) AS avg_txn_30d,
            COUNT(CASE WHEN has_credit_card = 0 THEN 1 END) AS no_credit_card_cnt,
            COUNT(CASE WHEN churn_flag = 1 THEN 1 END) AS churn_flag_cnt
        FROM gold.mart_customer_360
        WHERE cob_dt = DATE '{cob_dt}'
        GROUP BY rfm_segment
        ORDER BY customer_count DESC
    """,
    "Branch_Performance": """
        SELECT
            SUBSTR(primary_branch_code, 1, 3) AS region_prefix,
            primary_branch_code,
            COUNT(*) AS total_customers,
            COUNT(CASE WHEN customer_segment = 'VIP' THEN 1 END) AS vip_count,
            COUNT(CASE WHEN customer_segment = 'PRIORITY' THEN 1 END) AS priority_count,
            COUNT(CASE WHEN customer_segment = 'RETAIL' THEN 1 END) AS retail_count,
            ROUND(SUM(aum_total) / 1000000000, 2) AS total_aum_billion,
            ROUND(AVG(aum_total) / 1000000, 1) AS avg_aum_million,
            COUNT(CASE WHEN has_credit_card = 0 AND aum_total >= 100000000 THEN 1 END) AS cross_sell_cc_opportunity,
            COUNT(CASE WHEN churn_flag = 1 THEN 1 END) AS churn_risk_count,
            COUNT(CASE WHEN days_since_last_txn <= 30 THEN 1 END) AS active_30d
        FROM gold.mart_customer_360
        WHERE cob_dt = DATE '{cob_dt}'
        GROUP BY SUBSTR(primary_branch_code, 1, 3), primary_branch_code
        ORDER BY total_aum_billion DESC
    """,
    "Churn_Watchlist": """
        SELECT
            m.customer_id,
            m.full_name_masked,
            m.primary_branch_code,
            m.customer_segment,
            ROUND(m.aum_total / 1000000, 1) AS aum_million_vnd,
            m.aum_bucket,
            m.rfm_segment,
            ch.days_since_last_txn,
            ch.churn_risk,
            ch.txn_cnt_30d,
            ch.txn_cnt_90d,
            m.interaction_count_90d,
            m.primary_channel AS last_active_channel
        FROM gold.mart_customer_360 m
        JOIN gold.churn_prediction ch
            ON m.customer_id = ch.customer_id AND ch.cob_dt = m.cob_dt
        WHERE m.churn_flag = 1
          AND m.aum_total >= 50000000
          AND m.customer_segment IN ('PRIORITY', 'VIP')
          AND m.cob_dt = DATE '{cob_dt}'
        ORDER BY m.aum_total DESC, ch.days_since_last_txn DESC
        LIMIT 500
    """,
    "Product_Penetration": """
        SELECT
            customer_segment,
            aum_bucket,
            COUNT(*) AS total,
            ROUND(AVG(has_credit_card) * 100, 1) AS pct_has_credit_card,
            ROUND(AVG(has_savings) * 100, 1) AS pct_has_savings,
            ROUND(AVG(has_loan) * 100, 1) AS pct_has_loan,
            SUM(CASE WHEN has_credit_card = 0 THEN 1 END) AS opportunity_cc,
            ROUND(SUM(CASE WHEN has_credit_card = 0 THEN aum_total ELSE 0 END) / 1000000000, 2) AS cc_opportunity_aum_billion
        FROM gold.mart_customer_360
        WHERE cob_dt = DATE '{cob_dt}'
        GROUP BY customer_segment, aum_bucket
        ORDER BY customer_segment, aum_bucket
    """,
    "CrossSell_Candidates": """
        SELECT
            customer_id, full_name_masked, primary_branch_code, customer_segment,
            ROUND(aum_total / 1000000, 1) AS aum_million_vnd, aum_bucket, rfm_segment,
            txn_count_30d, days_since_last_txn, primary_channel
        FROM gold.mart_customer_360
        WHERE has_credit_card = 0
          AND aum_total > 100000000
          AND rfm_segment IN ('Champions', 'Loyal Customers')
          AND days_since_last_txn <= 30
          AND cob_dt = DATE '{cob_dt}'
        ORDER BY aum_total DESC
        LIMIT 1000
    """,
}


def fetch_all_dataframes(cob_dt: str) -> dict:
    conn = trino.dbapi.connect(
        host=TRINO_HOST,
        port=TRINO_PORT,
        user="airflow_report",
        catalog=TRINO_CATALOG,
    )
    dataframes = {}
    for sheet_name, sql_template in QUERIES.items():
        sql = sql_template.format(cob_dt=cob_dt)
        logger.info("Running query for sheet '%s'", sheet_name)
        df = pd.read_sql(sql, conn)
        dataframes[sheet_name] = df
        logger.info("  -> %d rows", len(df))
    conn.close()
    return dataframes


def build_excel(dataframes: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, df in dataframes.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
            ws = writer.sheets[sheet_name[:31]]
            for i, col in enumerate(df.columns, start=1):
                max_len = max([len(str(col))] + [len(str(v)) for v in df[col].astype(str).values[:200]])
                ws.column_dimensions[get_column_letter(i)].width = min(max_len + 2, 40)
    buf.seek(0)
    return buf.read()


def _df_to_table(df: pd.DataFrame, max_rows: int = 10) -> Table:
    display_df = df.head(max_rows)
    data = [list(display_df.columns)] + display_df.values.tolist()
    data = [[str(cell) for cell in row] for row in data]
    tbl = Table(data, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return tbl


def build_pdf(dataframes: dict, cob_dt: str) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        leftMargin=1.5 * cm, rightMargin=1.5 * cm,
    )
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Báo cáo Điều hành — Customer 360 Lakehouse", styles["Title"]))
    story.append(Paragraph(
        f"Kỳ báo cáo (cob_dt): {cob_dt} &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"Ngày sinh báo cáo: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 0.5 * cm))

    portfolio = dataframes["Portfolio_Overview"]
    total_customers = int(portfolio["customer_count"].sum())
    total_aum_billion = round(float(portfolio["total_aum_billion"].sum()), 1)
    churn_watchlist_count = len(dataframes["Churn_Watchlist"])
    cross_sell_count = len(dataframes["CrossSell_Candidates"])

    story.append(Paragraph("1. Tổng quan KPI", styles["Heading2"]))
    kpi_data = [
        ["Chỉ tiêu", "Giá trị"],
        ["Tổng số khách hàng", f"{total_customers:,}"],
        ["Tổng AUM (tỷ VND)", f"{total_aum_billion:,}"],
        ["Khách hàng churn watchlist (PRIORITY/VIP, AUM>=50tr)", f"{churn_watchlist_count:,}"],
        ["Khách hàng tiềm năng cross-sell thẻ tín dụng", f"{cross_sell_count:,}"],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[10 * cm, 6 * cm])
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.7 * cm))

    story.append(Paragraph("2. Phân bổ RFM Segment", styles["Heading2"]))
    story.append(_df_to_table(portfolio, max_rows=10))
    story.append(Spacer(1, 0.7 * cm))

    story.append(Paragraph("3. Top 5 chi nhánh theo AUM", styles["Heading2"]))
    branch = dataframes["Branch_Performance"].sort_values("total_aum_billion", ascending=False)
    story.append(_df_to_table(branch, max_rows=5))
    story.append(Spacer(1, 0.7 * cm))

    story.append(Paragraph("4. Product Penetration theo Segment", styles["Heading2"]))
    story.append(_df_to_table(dataframes["Product_Penetration"], max_rows=15))

    doc.build(story)
    buf.seek(0)
    return buf.read()


def upload_to_minio(key: str, data: bytes) -> None:
    endpoint = os.environ.get("MINIO_ENDPOINT", "http://minio:9000")
    bucket = os.environ.get("MINIO_BUCKET", "lakehouse")
    access_key = os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("MINIO_ACCESS_KEY")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY") or os.environ.get("MINIO_SECRET_KEY")

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
    )
    s3.put_object(Bucket=bucket, Key=key, Body=data)
    logger.info("Uploaded s3a://%s/%s (%d bytes)", bucket, key, len(data))


def run(cob_dt: str) -> None:
    dataframes = fetch_all_dataframes(cob_dt)

    excel_bytes = build_excel(dataframes)
    upload_to_minio(f"reports/{cob_dt}/executive_report_{cob_dt}.xlsx", excel_bytes)

    pdf_bytes = build_pdf(dataframes, cob_dt)
    upload_to_minio(f"reports/{cob_dt}/executive_summary_{cob_dt}.pdf", pdf_bytes)

    logger.info("Executive report completed for cob_dt=%s", cob_dt)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Executive Report Job")
    parser.add_argument("--cob_dt", required=True, help="Ngày xử lý YYYY-MM-DD")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    run(args.cob_dt)


if __name__ == "__main__":
    main()
