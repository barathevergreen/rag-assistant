.PHONY: setup index answers evaluate app
PYTHON := .venv/bin/python
TOKENIZERS_PARALLELISM ?= false

# Setup environment
setup:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt -c constraints.txt

# Build/rebuild vector index
index:
	$(PYTHON) -m src.ingestion.pdf_indexer

# Run the three assignment questions and save their JSON answers
answers:
	$(PYTHON) -m src.assignment --all --output results/assignment_answers.json

# Run the assignment's required question set
evaluate:
	$(PYTHON) -m src.assignment --all

# Launch Chainlit app
app:
	TOKENIZERS_PARALLELISM=$(TOKENIZERS_PARALLELISM) $(PYTHON) -m chainlit run src/app.py --port 8000

# Assignment workflow: index -> answer the required questions
all: index answers
