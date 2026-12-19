# Pickleball Swing Recognition

CS328 – Mobile Health Sensing and Analytics  
Fall 2026 | University of Massachusetts Amherst | Group 2

## Team Members

- Althan Nguyen
- Aidan Jiang
- Minh Anh Vuong

## Project Overview

The goal of this project is to detect, count, and classify pickleball swings using accelerometer and gyroscope data collected from a smartphone strapped to the participant's arm.

Our system recognizes five pickleball stroke types:

- Backhand
- Forehand
- Overhead
- Forehand slice
- Backhand slice

We first developed and evaluated our pipeline using simulated swings without ball contact. We then collected additional recordings with actual ball contact to evaluate how well the original models generalized to real playing conditions.

After observing poor generalization, we investigated possible causes and conducted a separate experiment in which both classifiers were trained and evaluated using real-contact data.

## Project Files

| File | Description |
| --- | --- |
| `data_exploration.ipynb` | Original five-class pipeline, simulated-data evaluation, mixed-stroke testing, real-contact evaluation, and error analysis |
| `data_exploration_real_contact.ipynb` | Separate three-class classification experiment trained and evaluated on real-contact data |
| `dataset/` | Extracted sensor recordings and dataset manifests |
| `requirements.txt` | Required Python packages |
| `CS328_Group 2_Final Project Presentation.pptx` | Final project presentation |
| `README.md` | Project documentation |

GitHub repository: https://github.com/ajiang05/CS328finalproject

## Running the Notebooks

Use Python 3.11 or newer.

First, create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter lab
```

Alternatively, open the notebooks in VS Code and select the project's `.venv` Python kernel.

The notebooks should be located in the project directory alongside the `dataset/` folder. Run all cells from top to bottom.

### Notebook 1: Original Pipeline

Open [data_exploration.ipynb](data_exploration.ipynb).

This notebook includes:

- Original dataset exploration and signal processing
- Swing detection and repetition counting
- Feature extraction and feature selection
- Decision Tree and Random Forest training
- Five-class classification evaluation
- Mixed-stroke sequence testing
- Evaluation on real-contact recordings without retraining
- Investigation of possible causes of poor generalization

### Notebook 2: Real-Contact Training

Open [data_exploration_real_contact.ipynb](data_exploration_real_contact.ipynb).

This is a separate experiment that trains and evaluates Decision Tree and Random Forest classifiers directly on real-contact recordings.

The notebook uses the same general detection and feature extraction pipeline as the original experiment but trains new classifiers using only real-contact data.

Both notebooks can be run independently. Tables, metrics, and visualizations are saved within the notebook outputs. Fitted models are recreated when the training cells are executed.

## Dataset and Data Collection

Sensor data was collected using SensorLogger on smartphones strapped to the participants' arms.

The accelerometer measures acceleration along the x, y, and z axes, while the gyroscope measures angular velocity along the same axes.

The dataset contains two collection conditions:

1. Simulated swings performed without ball contact.
2. Real-contact swings performed while hitting a pickleball.

### Original Simulated Dataset

The original dataset was collected from two participants, with 50 and 51 recordings respectively.

Each single-stroke recording contains 10 intended repetitions.

| Category | Recordings |
| --- | ---: |
| Backhand | 20 |
| Forehand | 20 |
| Overhead | 20 |
| Backhand slice | 19 |
| Forehand slice | 20 |
| Mixed-stroke sequences | 2 |
| **Total** | **101** |

The original dataset consists of 99 labeled single-stroke recordings and two separate mixed-stroke recordings.

The notebook combines the following manifests:

- `dataset/manifest.csv`: Original 60 single-stroke recordings.
- `dataset/additional_manifest.csv`: Additional 39 slice recordings and two mixed-stroke recordings.

The mixed-stroke recordings are kept separate from training, validation, and single-stroke classification evaluation.

### Real-Contact Dataset

Additional recordings were collected to evaluate the pipeline under actual ball-contact conditions.

There are 44 real-contact recording folders. One duplicate forehand recording was identified by comparing the SHA-256 fingerprints of its accelerometer and gyroscope files.

After removing the duplicate from the analysis, 43 unique recordings remain.

| Stroke Type | Unique Recordings | Intended Swings |
| --- | ---: | ---: |
| Backhand | 10 | 100 |
| Forehand | 13 | 130 |
| Overhead | 20 | 200 |
| **Total** | **43** | **430** |

Each real-contact recording contains 10 intended repetitions.

The initial real-contact manifest contains 26 recordings. Additional recording folders were uploaded afterward, so the notebooks combine manifest information with folder discovery to identify the complete real-contact dataset.

The confirmed expected repetition count of 10 is applied to all real-contact recordings, including recordings with missing counts in the original manifest.

The complete dataset contains 145 recording folders, representing 144 unique recordings after removing the identified duplicate.

Real-contact forehand slice, backhand slice, and mixed-stroke recordings were not collected.

### Dataset Structure

```text
dataset/
├── backhand/
├── backhand_real_contact/
├── backhand_slice/
├── forehand/
├── forehand_real_contact/
├── forehand_slice/
├── overhead/
├── overhead_real_contact/
├── unlabeled/
├── manifest.csv
├── additional_manifest.csv
└── real_contact_manifest.csv
```

Sensor recordings are stored in individual recording folders containing exported CSV files.

The extracted sensor files are used directly by the notebooks. Original recording ZIP archives, when available, are stored separately under `archives/`.

Recording labels describe the intended stroke type for the entire recording. Individual swing timestamps and boundaries have not been manually annotated.

## System Pipeline

The complete pipeline consists of the following steps:

```text
Sensor Data Collection
        ↓
Sensor Validation and Alignment
        ↓
Gyroscope-Based Swing Detection
        ↓
Swing Window Extraction
        ↓
Feature Extraction
        ↓
Stroke Classification
        ↓
Repetition Counting and Evaluation
```

## Signal Processing

The data loader validates sensor columns, finite measurements, increasing timestamps, sampling rates, and recording gaps.

Accelerometer and gyroscope measurements are aligned at 100 Hz over their common time coverage.

The pipeline does not extrapolate beyond the available sensor measurements or interpolate across gaps longer than 100 ms.

Sensor measurements remain in their native exported units.

For each sensor, we use the x, y, and z axes and calculate the signal magnitude:

```text
magnitude = sqrt(x² + y² + z²)
```

## Swing Detection and Repetition Counting

The swing detector uses gyroscope magnitude to identify candidate swing events.

The main detection steps are:

1. Calculate gyroscope magnitude.
2. Smooth the magnitude using a 150 ms RMS window.
3. Calculate adaptive high and low activity thresholds.
4. Identify candidate activity intervals.
5. Merge intervals separated by gaps of 350 ms or less.
6. Apply duration and peak-spacing constraints.
7. Extract swing windows with 150 ms padding and separate neighboring windows at their peak midpoints.

The pipeline uses variable-length swing windows rather than fixed-length sliding windows.

Detection settings are shared across all stroke classes. The detector does not receive the expected repetition count or stroke label when identifying candidate swings.

The `REP_SETTINGS` configuration controls the detection parameters.

Because the detected windows are not manually annotated, they are treated as candidate swings rather than verified individual stroke events.

## Feature Engineering

A total of 57 candidate features are extracted from each detected swing window.

For both accelerometer and gyroscope data, features are calculated using four signals:

- X-axis
- Y-axis
- Z-axis
- Magnitude

Seven features are extracted from each signal:

- Mean
- Standard deviation
- Minimum
- Maximum
- Root mean square (RMS)
- 95th percentile of absolute values
- Dominant frequency

The swing duration is included as an additional feature.

This gives:

```text
2 sensors × 4 signals × 7 features + 1 duration = 57 features
```

The feature set includes both time-domain and frequency-domain information.

## Classification Models

Two machine learning models are evaluated:

- Decision Tree
- Random Forest

A majority-class baseline is also included for comparison.

Feature selection compares three configurations:

- Top 8 features
- Top 16 features
- All 57 features

Four-fold cross-validation and GridSearch are used to select the model parameters and feature subsets based on mean validation macro F1 score.

Feature selection is performed within the development folds to prevent information leakage.

Train, validation, and evaluation splits are grouped by recording so that windows from the same recording do not appear in both training and evaluation sets.

Recording identifiers, device identifiers, labels, timestamps, and review flags are excluded from model inputs.

## Experiment 1: Five-Class Simulated-Stroke Classification

The original experiment uses 99 labeled single-stroke recordings covering all five stroke classes.

| Dataset Split | Recordings | Detected Windows |
| --- | ---: | ---: |
| Development | 80 | 813 |
| Evaluation | 19 | 188 |
| **Total** | **99** | **1,001** |

### Classification Results

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Majority baseline | 16.5% | 5.7% |
| Decision Tree | 91.0% | 91.0% |
| Random Forest | **98.4%** | **98.4%** |

Random Forest correctly classified 185 out of 188 detected evaluation windows.

Both classifiers achieved their best validation performance using all 57 features.

The Random Forest achieved a macro precision of 98.4% and a macro recall of 98.5%.

### Selected Model Configurations

Decision Tree:

- Maximum depth: 6
- Minimum samples per leaf: 3
- Features: 57

Random Forest:

- Number of trees: 150
- Maximum depth: None
- Minimum samples per leaf: 2
- Features: 57

### Feature Importance

Several gyroscope features were particularly informative for the Random Forest classifier.

| Feature | Importance |
| --- | ---: |
| Gyroscope X RMS | 6.85% |
| Gyroscope magnitude mean | 5.64% |
| Gyroscope Y mean | 5.06% |
| Gyroscope Z maximum | 5.01% |
| Accelerometer Z mean | 4.56% |

These results suggest that rotational movement provides useful information for distinguishing stroke types.

However, we did not independently train and compare accelerometer-only and gyroscope-only classifiers, so feature importance alone does not establish which sensor performs best.

## Repetition Counting Results

Repetition counting was evaluated separately from classification.

On the 80 original development recordings:

- 49 recordings had exactly 10 detected swings.
- Exact count agreement was 61.25%.
- Mean absolute count error was 0.61 swings per recording.

Two common detection problems were observed:

### Overcounting

Secondary motion peaks sometimes exceeded the detection thresholds and were treated as separate swings.

One backhand recording produced 15 detected swings instead of the intended 10.

Possible improvements include adjusting peak prominence, peak height thresholds, and minimum peak spacing.

### Undercounting

Multiple motion peaks were sometimes merged into a single activity interval.

One overhead recording produced only 6 detected swings instead of the intended 10.

Possible improvements include adjusting the low activity threshold and reducing the gap-merging duration.

## Mixed-Stroke Sequence Evaluation

Two mixed-stroke recordings were collected without ball contact and kept separate from model training and validation.

Both recordings followed the same intended sequence:

```text
Overhead → Forehand → Backhand → Forehand Slice → Backhand Slice
```

The unchanged detector produced:

| Recording | Intended Swings | Detected Windows |
| --- | ---: | ---: |
| Mixed recording 1 | 5 | 3 |
| Mixed recording 2 | 5 | 4 |

Neither complete sequence was successfully recovered.

Backhand slice was not predicted in either sequence by the Random Forest.

Because individual swing timestamps were not manually annotated, we cannot determine whether each missing stroke was missed by the detector, merged with another stroke, or incorrectly classified.

The expected sequence was used only for evaluation after prediction. It was not used to tune the detector or force the predicted order.

These results highlight an important limitation: high classification accuracy on detected windows does not guarantee successful recognition of a complete stroke sequence.

## Experiment 2: Evaluation on Real-Contact Data Without Retraining

The original five-class classifiers were evaluated on the 43 unique real-contact recordings without changing the trained models or detection parameters.

The real-contact recordings were not used to train or tune the original classifiers.

### Classification Results

For comparison, the simulated evaluation was restricted to backhand, forehand, and overhead recordings, since these are the three classes available in the real-contact dataset.

| Model | Simulated Evaluation | Real-Contact Evaluation |
| --- | ---: | ---: |
| Decision Tree | 91.4% | 4.5% |
| Random Forest | 98.3% | 4.9% |

The simulated comparison includes 116 detected windows. The real-contact evaluation includes 445 detected windows.

Both classifiers showed a substantial decrease in classification accuracy when evaluated on real-contact recordings.

Many real-contact strokes were incorrectly classified as other stroke types, including the slice classes.

This indicates that the original models did not generalize well to the new collection condition.

### Real-Contact Repetition Counting

| Stroke Type | Expected Swings | Detected Windows |
| --- | ---: | ---: |
| Backhand | 100 | 110 |
| Forehand | 130 | 127 |
| Overhead | 200 | 208 |
| **Total** | **430** | **445** |

Of the 43 recordings:

- 23 recordings had exactly 10 detected swings.
- Exact count agreement was 53.5%.
- Mean absolute count error was 0.67 swings per recording.

Although classification accuracy decreased substantially, the detector maintained relatively similar repetition-counting performance compared with the original simulated recordings.

However, matching the expected repetition count does not guarantee that every individual swing was correctly detected.

## Investigation of Possible Causes

We compared feature distributions between simulated and real-contact recordings to investigate possible explanations for the classification performance drop.

The analysis identified substantial changes in both axis-sensitive and magnitude-based features.

For example, the mean gyroscope magnitude was lower across all three real-contact stroke types.

| Stroke Type | Simulated Median | Real-Contact Median |
| --- | ---: | ---: |
| Backhand | 4.413 | 3.184 |
| Forehand | 5.421 | 4.343 |
| Overhead | 5.386 | 3.596 |

These values summarize recording-level feature distributions.

Other important features, such as accelerometer Z-axis mean, gyroscope X-axis RMS, and gyroscope Z-axis maximum, also showed changes between collection conditions.

Possible contributing factors include:

- Differences in phone orientation or placement.
- Differences in swing speed and technique.
- Actual ball-contact conditions.
- Differences in detected swing duration and window boundaries.
- Differences across devices and recording sessions.

Changes in magnitude-based features suggest that phone orientation alone is unlikely to explain the entire performance drop.

These findings are consistent with a distribution shift between simulated and real-contact data. However, the experiments do not establish the exact individual contribution of each possible cause.

## Experiment 3: Training on Real-Contact Data

A separate experiment is implemented in `data_exploration_real_contact.ipynb`.

Rather than training on simulated swings, this notebook trains Decision Tree and Random Forest classifiers using real-contact recordings from the beginning.

Only three stroke classes are included because real-contact slice recordings are unavailable:

- Backhand
- Forehand
- Overhead

The swing detector and original 57-feature extraction approach remain unchanged.

### Dataset Split

| Dataset Split | Recordings | Detected Windows |
| --- | ---: | ---: |
| Development | 35 | 363 |
| Evaluation | 8 | 82 |
| **Total** | **43** | **445** |

The evaluation recordings are kept separate from model training and hyperparameter selection.

### Classification Results

| Model | Accuracy |
| --- | ---: |
| Decision Tree | 95.1% |
| Random Forest | **98.8%** |

Random Forest correctly classified 81 out of 82 detected test windows.

Both models achieved their best validation performance using all 57 features.

Both classifiers also correctly classified all eight held-out recordings when predictions were aggregated at the recording level.

These results suggest that training on representative real-contact data is important for achieving high classification performance under real-contact conditions.

However, the original and retrained classifiers use different numbers of stroke classes and evaluation sets. Their overall accuracy values should therefore not be treated as a direct controlled before-and-after comparison.

The original real-contact evaluation is preserved in the first notebook. The separate retraining notebook is an exploratory follow-up experiment.

The two original mixed-stroke recordings are not included in the real-contact experiment because they were collected without ball contact and contain two slice classes that are unavailable in the real-contact training dataset.

## Limitations

The main limitations of this project are:

- Limited number of participants and recording sessions.
- No manually annotated individual swing timestamps or boundaries.
- Overcounting and undercounting caused by the swing detection algorithm.
- Incomplete mixed-stroke sequence recognition.
- Poor generalization from simulated swings to real-contact swings.
- No real-contact forehand slice or backhand slice recordings.
- No real-contact mixed-stroke recordings.
- No independent evaluation of accelerometer-only and gyroscope-only performance.
- No verified participant-independent or session-independent evaluation.

Classification accuracy is calculated using detected swing windows that inherit their recording-level labels. Missed swings are not included as classification errors.

Therefore, the reported classification accuracy should not be interpreted as the accuracy of the entire end-to-end swing recognition system.

The real-contact retraining results demonstrate performance on held-out recordings from the available dataset, not necessarily on unseen players or new playing environments.

## Future Work

Potential improvements include:

1. Collecting more recordings from different players, devices, and recording sessions.
2. Collecting real-contact forehand slice and backhand slice recordings.
3. Collecting real-contact mixed-stroke sequences and non-swing activities.
4. Manually annotating individual swing timestamps and boundaries.
5. Improving swing detection by adjusting adaptive thresholds, peak prominence, minimum peak spacing, and gap-merging duration.
6. Investigating orientation normalization and more robust features.
7. Comparing accelerometer-only, gyroscope-only, and combined sensor performance.
8. Evaluating retrained models on independent real-contact datasets.
9. Measuring end-to-end detection and classification performance using manually verified swing events.

## Conclusion

Our project demonstrates that smartphone motion sensors can be used to distinguish different pickleball stroke types.

Random Forest achieved 98.4% classification accuracy on detected windows from the original five-class simulated dataset. However, its performance decreased substantially when evaluated on real-contact recordings without retraining.

Further analysis revealed significant differences between simulated and real-contact feature distributions.

When trained directly on real-contact data, Random Forest achieved 98.8% classification accuracy on held-out windows in the separate three-class experiment.

These findings highlight two important requirements for reliable stroke recognition:

- A reliable swing detection algorithm.
- Training data that represents the conditions in which the system will be used.

High classification accuracy alone is not sufficient if individual swings cannot be reliably detected or if the training data does not represent real playing conditions.

## Presentation

The final presentation is included in:

[CS328_Group 2_Final Project Presentation.pptx](CS328_Group%202_Final%20Project%20Presentation.pptx)

The presentation summarizes the system pipeline, data collection, signal processing, feature engineering, classification results, repetition-counting errors, mixed-stroke evaluation, real-contact evaluation, and retraining experiment.