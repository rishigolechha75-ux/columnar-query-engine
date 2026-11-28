FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY qengine ./qengine
COPY bench ./bench

# Mount a directory of Parquet files at /app/data/warehouse, e.g.
#   docker run --rm -v "$PWD/data:/app/data" qengine query "select count(*) from trips"
ENTRYPOINT ["python", "-m", "qengine.cli"]
