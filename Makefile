.PHONY: install data train eval eval-hf serve app test lint
PY ?= python
HF_MODEL ?= deepset/xlm-roberta-base-squad2
install:
	$(PY) -m pip install -r requirements.txt
data:
	bash scripts/download_data.sh data/raw
train: data
	PYTHONPATH=src $(PY) -m arqa.train --epochs 3 --mlm-steps 800
	PYTHONPATH=src $(PY) -m arqa.evaluate --reader tiny --out eval_tiny-reader.json
eval: data
	PYTHONPATH=src $(PY) -m arqa.evaluate --reader best_sentence --out eval_best-sentence.json
	PYTHONPATH=src $(PY) -m arqa.evaluate --reader first_sentence --out eval_first-sentence.json
eval-hf: data
	PYTHONPATH=src $(PY) -m arqa.evaluate --reader hf --hf-model $(HF_MODEL)
serve:
	PYTHONPATH=src uvicorn arqa.api:app --reload
app:
	streamlit run app/streamlit_app.py
test:
	PYTHONPATH=src $(PY) -m pytest -q
lint:
	ruff check .
