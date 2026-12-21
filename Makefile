# 사용 예: make test / make test-all / make lint / make review / make run DISEASE=감기 CSV=NHIS_national_ready.csv
PY ?= python
DISEASE ?= 감기
CSV ?=

.PHONY: install test test-all lint run synthetic sample review-check review docker

install:
	$(PY) -m pip install -r requirements.txt

test:            ## 빠른 테스트 (노트북 전체 실행 제외)
	$(PY) -m pytest -q -m "not slow"

test-all:        ## 노트북 전체 실행 스모크 테스트 포함
	$(PY) -m pytest -q

lint:            ## 문법·미사용 이름 검사 (pyflakes 규칙)
	$(PY) -m ruff check --select F src scripts tests notebooks/disease_review/run.py

synthetic:       ## 합성 데이터 CSV 생성
	$(PY) scripts/make_synthetic_data.py synthetic_nhis.csv

sample:          ## 합성 월별 샘플로 다변량 흐름 전체 실행·검산 (약 15초)
	$(PY) scripts/run_sample.py

run:             ## 템플릿을 질환 하나에 대해 끝까지 실행
	$(PY) scripts/run_notebook.py --disease $(DISEASE) $(if $(CSV),--csv $(CSV),)

review-check:    ## 질병담당 실행 전 서버 점검 (패키지, 자료 로딩, 결과 폴더 권한)
	$(PY) notebooks/disease_review/run.py --check

review:          ## 질병담당 4개 노트북과 같은 10단계를 명령행에서 일괄 실행
	$(PY) notebooks/disease_review/run.py

docker:
	docker build -t nhis-ts . && docker run --rm nhis-ts
