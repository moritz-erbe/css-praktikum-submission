# CSS Praktikum

This repository contains the code for the project submission.

## Contents

- `src/`: prompt construction and Ollama helper code
- `Data_processing/`: preprocessing/evaluation code
  - `eval_pipeline.py`: loads the fixed train/test split, builds prompts,
    runs the LLM evaluation, computes metrics, and writes result files

## Data

Raw SPSS files (`*.sav`) and respondent-level derived CSV files are
intentionally not included because the project data may not be suitable for
public redistribution. The preprocessing script documents how the train/test
split was created from the local data files.
