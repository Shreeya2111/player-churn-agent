#!/bin/bash
# rebuilds everything from data/raw/wow-full.parquet. no API key needed.
# takes a while, mostly the model notebook
set -e
cd "$(dirname "$0")"
# warnings from libraries print file paths into the notebook outputs, I do not want those in the repo
export PYTHONWARNINGS=ignore
run_notebook() {
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/$1.ipynb
}
python src/make_data.py
run_notebook 1_audit
run_notebook 2_model
run_notebook 3_fairness
python src/score.py
python src/gold.py
# grades the saved agent runs, does not call the language model
run_notebook 4_agent_eval
run_notebook 5_monitoring
python -m pytest -q -rs tests
