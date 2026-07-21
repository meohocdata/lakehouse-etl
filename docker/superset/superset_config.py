import os

SECRET_KEY = os.environ.get("SUPERSET_SECRET_KEY", "change-me-in-prod")

SQLALCHEMY_DATABASE_URI = (
    f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
    f"@postgres:5432/superset"
)

FEATURE_FLAGS = {
    "ALERT_REPORTS": False,
}

# Dev stack: query đồng bộ, không dùng Celery/Redis worker riêng
class CeleryConfig:
    broker_url = "sqla+sqlite:///celerydb.sqlite"
    result_backend = "db+sqlite:///celery_results.sqlite"

CELERY_CONFIG = CeleryConfig
