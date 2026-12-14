# Training and evaluation

Runs on Kaggle GPUs. Evaluation also works on a CPU.

| File | Purpose |
|---|---|
| `train.py` | Train one configuration |
| `run_queue.py` | Run many trainings across GPUs, resume after interruptions, stop before the time limit |
| `evaluate.py` | Evaluate one model on one dataset split |
| `metrics.py` | Detection metrics computed from raw predictions |
| `summarize.py` | Combine all runs into tables (mean and standard deviation over seeds) and figures |
| `cv_summarize.py` | Summarise cross-validation, with bootstrap confidence intervals |
| `analysis.py` | Break results down by pothole size and image condition |
| `seed_utils.py` | Set seeds and record the software environment |
