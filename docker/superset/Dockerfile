# Superset + Trino driver (không có sẵn trong image gốc)
FROM apache/superset:3.1.0

USER root
RUN pip install --no-cache-dir \
    trino==0.328.0 \
    sqlalchemy-trino==0.5.0 \
    psycopg2-binary==2.9.9

COPY superset_config.py /app/pythonpath/superset_config.py

USER superset
