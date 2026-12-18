# Pickleball Swing Detector

SensorLogger accelerometer and gyroscope analysis for **backhand, forehand, overhead, forehand slice, and backhand slice**. The complete workflow lives in [data_exploration.ipynb](data_exploration.ipynb). See [plan.md](plan.md) for the original architecture and milestones.

## Run the notebook

Use Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab data_exploration.ipynb
```

In VS Code, open the notebook, select the project's `.venv` Python kernel, and run cells from top to bottom. Inline Altair charts need internet access for their JavaScript renderer. Tables, metrics, plots, and checks are saved inside the notebook; no separate HTML report is generated. Fitted model objects are recreated by rerunning the training cells.

## Data layout

ZIPs are in `archives/<category>/`; extracted CSVs are in `dataset/<category>/<recording>/`.

| Category | Recordings | Use |
| --- | ---: | --- |
| `backhand` | 20 | Single-stroke training/evaluation |
| `forehand` | 20 | Single-stroke training/evaluation |
| `overhead` | 20 | Single-stroke training/evaluation |
| `backhand_slice` | 19 | Single-stroke training/evaluation |
| `forehand_slice` | 20 | Single-stroke training/evaluation |
| `unlabeled` | 2 | Separate sequence replay only |

The notebook combines [dataset/manifest.csv](dataset/manifest.csv), containing the original 60 recordings, with [dataset/additional_manifest.csv](dataset/additional_manifest.csv), containing 39 slice recordings and two blank-label sequence recordings. All 101 recordings have matching ZIPs and extracted files. The 20 slice recordings supplied as extracted folders have verified ZIP copies created from their CSVs.

Single-stroke labels come from recording names. The two sequence files keep blank recording-level labels because they contain multiple stroke types. Their user-supplied expected order is kept separately in the notebook for comparison after prediction:

**overhead → forehand → backhand → forehand slice → backhand slice**

### Real-play recordings with ball contact

Twenty-six additional recordings are stored separately from the original simulated swings: the first batch of ten contains overhead smashes, the second batch of ten contains backhand hits, and the third batch of six contains forehand hits with ten reps per recording.

- ZIPs: `archives/overhead_real_contact/`, `archives/backhand_real_contact/`, and `archives/forehand_real_contact/`.
- Extracted sensor CSVs: matching folders under `dataset/<stroke>_real_contact/<recording_id>/`.
- Inventory and provenance: [dataset/real_contact_manifest.csv](dataset/real_contact_manifest.csv).

The six forehand ZIPs and recording folders use `forehand_real_contact_10rep-<original_timestamp>` names. The manifest preserves all original archive filenames in `original_archive_name`; overhead and backhand archive names are unchanged.

The user identified these recordings as overhead smashes, backhand hits, and forehand hits from real play with ball contact; the earlier collection used simulated swings while holding the phone, without ball contact. Their class labels are `overhead`, `backhand`, and `forehand`; `real_play_ball_contact` records the collection condition, not a new stroke class. Labels describe the recording's stroke type, not individually verified event times. The six forehand recordings have user-reported `expected_rep_count=10`; counts for the earlier two batches remain unknown and blank.

The manifest includes archive SHA-256 checksums and reserves these recordings for separate real-contact evaluation. The current notebook reads only the two original manifests, so these twenty-six recordings are not yet included in training, evaluation, or the saved results. There are now 127 recordings on disk: the existing 101 plus these 26.

## Processing and feature exploration

The loader checks sensor columns, finite measurements, increasing timestamps, sample rates, and gaps. It aligns accelerometer and gyroscope measurements at 100 Hz over their common coverage, without extrapolation or interpolation across gaps longer than 100 ms. Sensor values remain in native export units.

The rep counter uses smoothed gyroscope magnitude and shared settings for all classes. It does not receive stroke labels or expected counts. Inspect `count_report` and change `COUNTER_RECORDING_ID` to review numbered peaks and shaded windows. `REP_SETTINGS` controls smoothing, activity thresholds, and timing. All candidate windows remain unreviewed.

Recording-level exploration comes first. Classification extracts 56 time/frequency features from each detected swing, plus its duration: 57 candidates. Magnitude and individual x/y/z signals both supply features.

## Five-class classification

Sections 13–17 train decision tree and random forest classifiers using 99 labeled recordings. The deterministic stroke/device split currently assigns 80 recordings to development and 19 to evaluation. All swings from one recording, including exact duplicate sensor fingerprints, stay in the same validation fold.

Four-fold grouped GridSearch compares the top 8, top 16, and all 57 features, along with depth and minimum leaf size. Feature selectors fit only within development training folds; the criterion is mean validation macro F1. Device IDs, labels, review flags, and timestamps are excluded from model inputs. The notebook reports selected features, impurity importance, tree rules, per-class precision/recall/F1, confusion matrices, and detection coverage.

The original three-class evaluation recordings were observed in an earlier run. The expanded holdout is therefore a descriptive comparison, not a wholly fresh final benchmark. Participant/session mappings are not verified; these results do not establish performance on unseen people or sessions. Missed reps are not counted as classification errors, and automatically detected windows inherit their recording labels.

## Separate sequence testing

Sections 18–19 replay both recordings in `dataset/unlabeled/` after model settings and feature choices are fixed. Those files never enter training, validation, or the single-stroke evaluation split.

Both models predict each detected swing independently. The displayed model is selected by development validation macro F1. `sequence_comparison` shows predicted orders for both recordings and both models; timelines mark detected windows and predicted classes. Model scores are uncalibrated and should not be treated as verified probabilities of correctness.

The expected order is used only after prediction. No detections or classes are forced to fit it. A positional match rate is shown only when exactly five usable events are detected; a different count requires timing review. An exact sequence match is an order-level check, not timestamp-verified event accuracy.

The notebook includes the original nine signal-processing checks plus sequence comparison, idle-signal, and data-isolation checks. Manually annotate event times and correct boundaries before treating results as final. Sensor-only comparisons remain future work.

## Presentation

[Pickleball_Final_Presentation.pptx](Pickleball_Final_Presentation.pptx) summarizes the current **five-class** experiment and both mixed-sequence tests. It includes 14 slides, speaker notes, actual signal plots, updated confusion matrices, and the unsuccessful full-sequence results. Timing remains eight minutes of presentation plus two minutes of Q&A. [View the slide overview](presentation/slide_overview.png). The builder in `presentation/build_presentation.py` reuses saved notebook results without retraining models.
