# 재현용 컨테이너: 합성 데이터 또는 마운트한 실제 CSV 로 테스트·템플릿 실행
#   docker build -t nhis-ts .
#   docker run --rm nhis-ts                                   # 전체 테스트
#   docker run --rm -v "$PWD/data:/data" -v "$PWD/results:/app/results" nhis-ts \
#       python scripts/run_notebook.py --disease 감기 --csv /data/NHIS_national_ready.csv
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-nanum \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . .
RUN useradd --create-home analyst && chown -R analyst /app
USER analyst
RUN python -m ipykernel install --user --name python3

CMD ["python", "-m", "pytest", "-q"]
