# Airflow scheduler with this project installed, for running the refresh DAG for real.
FROM apache/airflow:2.10.5-python3.11

USER airflow
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=airflow:root pyproject.toml README.md /opt/clinicalnoterag/
COPY --chown=airflow:root clinicalnoterag /opt/clinicalnoterag/clinicalnoterag
COPY --chown=airflow:root dags /opt/clinicalnoterag/dags
# The API server's dependencies clash with Airflow's, so install only what the refresh
# tasks import.
RUN pip install --no-cache-dir "apache-airflow==2.10.5" faiss-cpu "psycopg[binary]>=3.1" \
        pydantic-settings python-dotenv rank-bm25 "sentence-transformers>=2.7" \
    && pip install --no-cache-dir --no-deps /opt/clinicalnoterag

ENV AIRFLOW__CORE__DAGS_FOLDER=/opt/clinicalnoterag/dags \
    AIRFLOW__CORE__LOAD_EXAMPLES=False \
    AIRFLOW__CORE__EXECUTOR=SequentialExecutor \
    PYTHONPATH=/opt/clinicalnoterag \
    HF_HOME=/opt/airflow/hf
WORKDIR /opt/airflow
CMD ["standalone"]
