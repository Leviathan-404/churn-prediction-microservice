install:
	pip install --upgrade pip &&\
		pip install -r requirements.txt

coverage:
	python -m pytest --cov=src --cov=main --cov-report=term-missing

test:
	python -m pytest 

format:
	black .

lint:
	pylint --disable=R,C *.py

all:
	install coverage test format lint