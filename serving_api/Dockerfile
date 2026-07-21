# Lakehouse ML Serving API - FastAPI (REST) + gRPC (Churn + NBO)
FROM python:3.11-slim

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /serving_api

COPY serving_api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY serving_api/app ./app

# feature_definitions là "feature store" nhẹ dùng chung với code_etl/ml/*/train.py
# (single source of truth cho feature list, tránh 2 nơi định nghĩa bị lệch nhau)
COPY code_etl/shared/feature_definitions ./feature_definitions

# Sinh gRPC stub từ .proto lúc build - mỗi model có thư mục proto riêng
RUN python -m grpc_tools.protoc \
    -I app/models/churn \
    --python_out=app/models/churn \
    --grpc_python_out=app/models/churn \
    app/models/churn/churn.proto \
    && python -m grpc_tools.protoc \
    -I app/models/nbo \
    --python_out=app/models/nbo \
    --grpc_python_out=app/models/nbo \
    app/models/nbo/nbo.proto

EXPOSE 8000 50051

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
