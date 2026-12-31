# TenseBots: run `make setup` once, then `make serve` or `make web`.
PY := .venv/bin/python

setup: .venv/ready engine
.venv/ready: server/requirements.txt agents/orion/requirements.txt
	python3 -m venv .venv
	$(PY) -m pip install -q -r server/requirements.txt -r agents/orion/requirements.txt
	touch $@

engine: .venv/ready
	$(MAKE) -C neuralnetwork all python

serve: engine
	$(PY) server/tenseserver.py

test: 
	$(MAKE) -C neuralnetwork test

web:
	cd web && npm install && npm run dev

.PHONY: setup engine serve test web
