# Pickleball Swing Detector Architecture and Pipeline Plan

The application will count reps in accelerometer and gyroscope recordings and classify individual swings as **forehand, backhand, or overhead**. Before training, build and validate the rep counter, then explore which swing features distinguish the classes. The project proposal focuses on forehand and backhand, so evaluate those two classes first and add overhead as an extension.

## Architecture

```mermaid
flowchart TD
    A[SensorLogger recordings] --> B[Import and validate data]
    B --> C[Align sensors and filter noise]
    C --> D[Detect reps and segment individual swings]
    D --> R[Review rep counts and swing boundaries]
    R --> E[Extract and explore swing features]
    E --> V[Select features using development data]
    V --> F[Train and evaluate classifier]
    F --> G[Save model and preprocessing settings]
    G --> H[Application]
    H --> I[Upload recording]
    I --> J[Run the same processing pipeline]
    J --> K[Show swing labels and counts]
```

Use one shared processing pipeline for training and the application so uploaded recordings are processed consistently.

## 1. Organize and Validate the Data

Keep the existing structure:

```text
archives/<stroke>/<recording>.zip
dataset/<stroke>/<recording>/<sensor>.csv
dataset/manifest.csv
```

Extend the manifest with `participant_id`, `session_id`, and sensor placement where known. These fields help evaluate whether the model works across recording sessions and people.

Assign development and held-out test groups before tuning preprocessing, rep detection, or feature selection. Explore and tune on development recordings only; keep test recordings untouched until the final evaluation. Keep recordings from the same session or participant together when that is the evaluation goal.

For each recording, check that accelerometer and gyroscope files exist, timestamps increase correctly, and measurements contain valid numbers. Flag missing data and unusually large gaps for review.

## 2. Preprocess Sensor Measurements

Start with the calibrated `Accelerometer.csv` and `Gyroscope.csv` files.

- Align both sensors using their elapsed timestamps.
- Resample them onto a shared time grid, choosing the sampling rate after inspecting the recordings.
- Apply a low-pass filter to reduce noise.
- Calculate acceleration and angular-velocity magnitudes alongside the three individual axes.

Keep raw recordings unchanged and save processed outputs separately.

## 3. Build and Validate the Rep Counter

Each recording contains approximately 10 reps, but the model needs a separate example for each swing.

Build a rep counter that works without knowing the stroke label or expected number of reps. Detect candidate swings using peaks in acceleration and angular-velocity magnitude. Compare the signals on development recordings to choose a detection rule. Tune peak prominence, minimum time between reps, and an activity threshold to suppress idle motion and multiple peaks from one swing. Extract a window around each accepted event.

**Plot the detected windows and review them before training.** Flag recordings where detection finds more or fewer than 10 swings; do not force every recording into 10 segments. The first segmentation pass will likely need adjustments.

Manually mark rep times and swing boundaries in a development subset covering every stroke and available participant/session. Check event timing as well as total counts: a missed swing and an extra detection can cancel out in the count. Match detected events to reviewed events one-to-one within a documented time tolerance.

Evaluate the counter with:

- Mean absolute count error per recording and the proportion of recordings counted exactly.
- Event precision and recall against manually marked reps.
- Visual inspection of missed reps, duplicate detections, idle motion, and clipped swing windows.

Save a recording-level count report containing expected count, detected count, count error, and review status. Treat 10 reps as an expected count to verify, not a detection target. Save detector settings and review corrections so later feature extraction is reproducible. Choose and document acceptance criteria before evaluating the counter; proceed to feature exploration once reviewed swing windows are reliable.

Save a swing index containing:

```text
swing_id, recording_id, label, start_time, end_time
```

## 4. Extract and Explore Features Before Training

Create one feature row per swing. Initial features can include:

| Feature group | Measurements |
| --- | --- |
| Acceleration | Mean, standard deviation, minimum, maximum, and RMS for each axis |
| Angular velocity | The same statistics for each gyroscope axis |
| Motion magnitude | Peak, mean, and variability |
| Timing | Swing duration and time to peak |
| Frequency | Dominant frequency and spectral energy, if useful |

Begin with time-domain features, then measure whether frequency-domain features improve results.

Save a feature table with one row per reviewed swing, retaining its label, recording ID, participant/session metadata, and start/end times. Keep identifiers and labels out of the model's feature columns.

Explore features on development data before fitting a classifier:

1. Plot representative aligned swing traces for each class to inspect motion patterns and segmentation quality.
2. Compare feature distributions by stroke using boxplots or histograms.
3. Plot promising feature pairs to inspect class overlap.
4. Inspect correlations to identify redundant features and check for missing, constant, or extreme values.
5. Compare distributions across participants and sessions to see whether apparent class differences may reflect recording conditions.
6. Select an initial feature set and record why each feature is included. Treat visual separation as a hypothesis to validate, not evidence of model accuracy.

Deliver a feature table, exploratory plots, and a short record of findings before beginning training. Any learned imputation, scaling, or feature selection must be fitted within training folds during model evaluation.

## 5. Train and Evaluate

Start with a Random Forest classifier as the baseline.

Keep all swings from one recording in the same split. For the proposal's cross-session evaluation, keep entire sessions separate; for testing on unseen players, keep entire participants separate. Assign these groups **before creating training windows**.

Compare three experiments using identical splits:

1. Accelerometer only.
2. Gyroscope only.
3. Both sensors combined.

Report accuracy, per-class precision and recall, and a confusion matrix. Include a majority-class baseline and inspect misclassified swings. Use validation data for model choices and reserve the test set for final evaluation.

## 6. Build the Application

Start with an upload-based application:

1. Upload a SensorLogger ZIP.
2. Validate and process the recording.
3. Count reps and display their detected times, with a signal plot for review.
4. Classify the detected swings once the trained model is available.
5. Display each swing's time and predicted label.
6. Show the total rep count, totals for each stroke, and allow CSV export.

An upload workflow fits the existing data collection process. Live detection can be a later extension.

## Implementation Order

Build **data validation and group assignment → signal plots → rep counter and manual review → feature extraction and exploration → baseline training and evaluation → sensor comparisons → application**.

The first milestone is a working rep counter with reviewed counts and swing windows. The second is an explored feature table and documented initial feature set. Begin classifier training only after these two milestones are complete.
