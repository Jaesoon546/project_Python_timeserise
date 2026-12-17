# 사용 예: make test / make test-all / make run DISEASE=감기 CSV=NHIS_national_ready.csv
PY ?= python
DISEASE ?= 감기
CSV ?=

.PHONY: install test test-all run synthetic docker

install:
	$(PY) -m pip install -r requirements.txt

test:            ## 빠른 테스트 (노트북 전체 실행 제외)
	$(PY) -m pytest -q -m "not slow"

test-all:        ## 노트북 전체 실행 스모크 테스트 포함
	$(PY) -m pytest -q

synthetic:       ## 합성 데이터 CSV 생성
	$(PY) scripts/make_synthetic_data.py synthetic_nhis.csv

run:             ## 템플릿을 질환 하나에 대해 끝까지 실행
	$(PY) scripts/run_notebook.py --disease $(DISEASE) $(if $(CSV),--csv $(CSV),)

docker:
	docker build -t nhis-ts . && docker run --rm nhis-ts
