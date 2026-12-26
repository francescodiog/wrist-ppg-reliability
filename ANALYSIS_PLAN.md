# Analysis plan

The questions, the validation and the main metrics were written before computing any result. The start of the calibration and the timing
analysis were decided after checking the data. The comparison with and without memory was added
after seeing the baseline results and before training the model.

## Questions

1. How large is the error of wrist heart rate (HR) compared with ECG, by subject and by activity?
2. Can unreliable estimates be detected from wrist signals alone, in a person never seen before?
3. How much does a short personal recalibration help, and for which subjects?

## Data

- PPG-DaLiA: 15 adults, one session each.
- 8 s windows with a 2 s shift. The reference is the ECG-derived HR.
- Transitions between activities are included in the main result and also reported separately.
- Incomplete recordings are kept for their valid part and reported.

## Validation

- Outer loop: leave one subject out. The test subject is used only for the final evaluation.
- Inner loop: grouped by subject, inside the training subjects. Hyperparameters and the choice
  of the target are made here.
- Windows are never split at random.
- Confidence intervals: 95%, bootstrap over subjects, 10,000 resamples, seed 42.
- Each processing step states whether it uses future samples.

## Timing of the wrist signal

The wrist PPG arrives later than the ECG (see `results/tables/dataset_checks.csv`).

- **Main analysis:** official alignment of the dataset, without corrections.
- **Sensitivity analysis:** the PPG is moved earlier by the median starting delay of the training
  subjects. The delay of the test subject is never used, because it needs the ECG.

## Preprocessing

- Activity of a window: the one that covers most of it. Ties with a transition count as transition.
- Band-pass filter: 0.5-4 Hz, order 2, forwards and backwards inside each 8 s window.
  It uses no samples outside the window.
- Spectrum: Hann taper, zero-padding to 60 s, one point per bpm.

## HR estimation (question 1)

Methods:

- (a) constant HR, equal to the mean of the training subjects;
- (b) PPG spectral peak;
- (c) spectral method that uses the accelerometer to reject motion frequencies;
- (d) gradient boosting with two possible targets: absolute HR, or correction to the spectral peak.

For (d), the inner loop chooses the target in each outer fold. The chosen version is the main
result. Both versions are also reported for all subjects.

- **Primary metric:** MAE computed for each subject, then averaged over subjects.
- **Primary comparison:** (d) against (c), both with memory (see "Model").
- **Secondary:** MAE by activity, Bland-Altman for repeated measures, percentage of windows
  within 5 and 10 bpm.

### Baseline settings

- Estimates of (b) and (c) can only fall between 40 and 200 bpm.
- Method (c) rejects PPG peaks within 7.5 bpm of a movement peak, then takes the highest one left.
  It falls back to (b) if the wrist is almost still or if no credible peak is left.
- Its three thresholds (motion level, accelerometer peak height, PPG peak height) are chosen
  among 36 combinations, by the lowest mean MAE over the training subjects of each outer fold.

### Model

Four methods are compared. None of them uses future windows.

| | Current window | Current window and previous 30 s |
|---|---|---|
| Baseline (c) | estimate of (c) | median of the recent estimates of (c) |
| Gradient boosting (d) | model 1 | model 2 |

- **Main comparison:** model 2 against (c) with memory.
- The length of the memory is fixed at 30 s. No other value is tried.
- Features: 20 from the current window, plus 6 that summarise the memory. Reference HR and
  activity are never features.
- Gradient boosting minimises the absolute error, with 200 trees, learning rate 0.05 and at
  least 100 windows per leaf. Each training subject has the same total weight.
- Chosen in the inner loop (5 groups of subjects): target (absolute HR or correction to the
  spectral peak) and leaves per tree (7 or 31). The inner loop uses one window in four, so
  these windows do not overlap.

## Reliability (question 2)

- The reliability model is trained on out-of-fold errors of the training subjects only.
  It never uses ECG as an input.
- It predicts the absolute error of model 2 from the same 26 features, plus the estimate and its
  distance from the spectral peak. It has 31 leaves per tree, not tuned.
- Windows are ranked by predicted error within each test subject, so that all subjects have
  the same coverage. This ranking needs the whole recording, so it is retrospective.
- **Primary metric:** MAE at 80% coverage, averaged over subjects.
- **Comparisons:** random rejection and rejection based on motion only.
- **Secondary:** the full error-coverage curve, and a fixed threshold learned on the training
  subjects, as a real device would need.
- Rejecting uncertain windows was already studied on this dataset (arXiv 2306.07730 and
  arXiv 2612.08719), so this analysis is not presented as new.

## Recalibration (question 3)

The correction is a single offset per subject: the median of (reference HR - estimated HR) over
the calibration windows. It needs a reference HR during calibration.

| Condition | Calibration data |
|---|---|
| None | no recalibration |
| R2, R5, R10 | first 2, 5 or 10 minutes from the first "sitting" label |
| M5 | first 3 minutes from the same point, plus the first 2 minutes of the first movement activity |

- Movement activities: stairs, table soccer, cycling, walking.
- Calibration starts at the first "sitting" label because one subject (S10) spends most of the
  first 10 minutes in transitions.
- M5 and R5 use the same amount of data, so their difference reflects the content of the
  calibration and not its length.
- All conditions are evaluated on the same windows. These start 60 s after the end of the
  longest or latest calibration segment.
- **Primary metric:** change in MAE for each subject compared with no recalibration.
- **Primary comparisons:** R5 against None, and M5 against R5.
- The best possible offset, computed on the evaluation windows, is shown only as a reference.
- The number of subjects who get worse is always reported.

## Limits known in advance

- 15 adults and one session: no conclusion about growth or long-term use.
- Activity order may be similar across subjects, so activity and time can be confounded.
- Published values are only a reference, because the protocols may differ.