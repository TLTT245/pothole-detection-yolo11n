# Command-line tools

Run from the repository root, for example `python -m tools.extract_frames --help`. Some scripts expect the project's own data folders, which are not included.

| File | Purpose |
|---|---|
| `verify_test_leakage.py` | Compare the 80-image test set with all other images again |
| `review_video_gt.py` | HTML page for a person to review the video ground truth |
| `mark_video_gt.py` | Mark when each pothole is visible in a video |
| `eval_video_events.py` | Score video results: recall, false alarms per minute, duplicate counts |
| `condition_sheet.py` | HTML page for tagging image conditions (wet, puddle, blur, dark) |
| `error_analysis.py` | Analyse errors on the test set |
| `test_predictions.py` | Draw predictions and count TP, FP and FN per image |
| `test_frame_gate.py` | Test the blur and shake filter with artificial errors |
| `dump_preds.py` | Save per-image predictions as JSON for `src/analysis.py` |
| `summarize_seed_groups.py` | Average the analysis reports over seeds |
| `extract_frames.py` | Extract video frames for labelling |
| `prepare_upload.py` | Rename and compress new photos before labelling |
| `prelabel_tn5.py` | Semi-automatic labelling: the model proposes boxes, a reviewer keeps, adds or drops them |
| `prepare_tn5_raw.py` | Filter wet-road images before labelling |
| `build_tn4_data.py` | Build the added field-photo dataset |
| `build_tn5_data.py` | Build the added wet-road dataset |
| `prepare_wet_test.py` | Prepare an unlabelled wet-road test set |
| `bench_speed.py` | Compare PyTorch and OpenVINO speed on a CPU |
| `bench_pipeline.py` | Measure speed, CPU and memory of the full video pipeline |
| `kaggle_auto.py` | Upload data, run notebooks and download results with the Kaggle CLI |
| `package_code.py` | Zip the code for upload to Kaggle |
| `py_to_ipynb.py` | Convert `.py` scripts to notebooks |
