
.PHONY: install coverage test format lint run all

install:
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt

coverage:
	python -m pytest --cov=src --cov=app --cov-report=term-missing

test:
	python -m pytest

format:
	black .

lint:
	pylint --disable=R,C app.py src/*.py tests/*.py

run:
	uvicorn app:app --reload

all: install test coverage format lint
