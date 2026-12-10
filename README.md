# Pickleball Swing Detector

SensorLogger accelerometer and gyroscope data for exploring and classifying backhand, forehand, and overhead swings. See [plan.md](plan.md) for the pipeline and milestones.

## Notebook workflow

Open [data_exploration.ipynb](data_exploration.ipynb) in VS Code or JupyterLab. All loading code, quality checks, feature extraction, plots, and processing tests live in the notebook. Tables and chart outputs are saved with it; no external exploration report is generated.

Use Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab data_exploration.ipynb
```

In VS Code, select the project's `.venv` Python environment as the notebook kernel. Run cells from top to bottom. The notebook locates `dataset/manifest.csv` from the project root or a subdirectory. Inline Altair charts need internet access to load their JavaScript renderer.

## Notebook contents

1. Manifest inspection and recording counts.
2. Sensor loading, timestamp validation, sampling rates, and gap checks.
3. Provisional recording-level development/test split.
4. Sensor alignment at 100 Hz and magnitude calculation.
5. A configurable full-recording signal plot.
6. Example axis and magnitude traces for each stroke/device combination.
7. A configurable magnitude-based rep counter, per-recording count checks, and annotated review plots.
8. Extraction of 56 features per development recording.
9. Feature distributions, scatterplots, and correlations.
10. Synthetic processing checks, observations, and next steps.
11. Candidate-swing feature extraction and grouped feature selection.
12. Decision tree and random forest tuning and held-out classification evaluation.

The original three-class dataset contains 60 recordings: 20 per stroke. The notebook explores 48 development recordings and reserves 12 for testing. Test signals receive quality checks but are excluded from development feature exploration; their swing features are extracted only for the final fixed-model evaluation. Exact duplicate sensor files stay in one split.

## Additional recordings

The December 10 batch adds 21 recordings, with original ZIPs in `archives/` and extracted CSVs in `dataset/`, using matching subfolders:

- `backhand_slice/`: 9 recordings.
- `forehand_slice/`: 10 recordings.
- `unlabeled/`: 2 recordings named `servefhbhfsbs`, pending individual-swing annotations.

Each recording retains its original filename as its folder name. [dataset/additional_manifest.csv](dataset/additional_manifest.csv) indexes this batch. Slice labels come from the recording names; the two unannotated sequence files have empty class labels. The original [dataset/manifest.csv](dataset/manifest.csv) remains the input for the existing three-class notebook and its saved results. The new recordings have not been added to training or used to change the existing split.

Phone device IDs identify hardware, not participants. Add verified participant/session labels and adjust grouping before evaluating performance on unseen players or sessions. Adding or renaming recordings can change the provisional split; freeze the inventory and split before evaluation.

The exploratory sections summarize whole recordings, including rest periods. The classification sections extract 56 signal features plus duration from each candidate swing window. The prototype rep counter uses smoothed gyroscope magnitude and shared thresholds across all strokes. It compares counts against the collection protocol's expected 10 reps afterward; it does not force that count. All detected windows remain unreviewed.

Run the notebook, inspect `count_report`, and change `COUNTER_RECORDING_ID` in the rep review cell to inspect another development recording. The plot shows numbered peaks, thresholds, and shaded swing windows alongside acceleration magnitude. `REP_SETTINGS` controls smoothing, thresholds, and timing; after changing settings, rerun the counter definition, batch counting, and review cells. `rep_events` contains candidate swing boundaries in the original elapsed-time coordinate. Review matching counts as well as mismatches before accepting swing windows.

## Classification

Sections 13–17 train decision tree and random forest models for all three strokes. Feature selection compares 8, 16, and all 57 candidate features. Both the selector and classifier are fitted within each development training fold, keeping complete recordings and exact duplicate sensor files together. Depth and leaf size are tuned using mean validation macro F1. Device IDs and other identifiers are excluded from feature inputs.

After configurations are fixed, the notebook processes the 12 reserved recordings and reports swing-level accuracy, macro precision/recall/F1, per-class metrics, confusion matrices, majority-vote recording accuracy, and detection coverage. The selected feature lists, importance plots, tree rules, and predictions are saved as notebook outputs. Fitted pipelines are available in `trained_models` after execution; rerun the notebook to recreate them.

Install the updated `requirements.txt` before running the classification sections; they require scikit-learn. Results are preliminary because swing windows are unreviewed and labels are inherited from their source recordings. Test results use the existing holdout; changes made after inspecting them require a new untouched holdout for a fresh final evaluation.
