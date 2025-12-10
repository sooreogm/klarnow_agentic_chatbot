# Variables
VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(PYTHON) -m pip
UVICORN := $(VENV)/bin/uvicorn
ALEMBIC := $(VENV)/bin/alembic

# Migration message (can be overridden: make migrate MESSAGE="your message")
MESSAGE ?= "auto migration"

.PHONY: create install update run activate docker-build docker-run start

create:
	python3 -m venv .venv

install:
	$(PIP) install -r requirements.txt

run: venv
	$(PYTHON) main.py

start:
	$(UVICORN) app.main:app --reload --port 8001

activate:
	@echo "Run: source .venv/bin/activate"

docker-build:
	docker build -t klarnow_ai .

docker-run:
	docker run -p 9090:8000 klarnow_ai