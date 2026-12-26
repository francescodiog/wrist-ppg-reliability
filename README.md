# Wrist PPG heart rate: error, reliability and personal recalibration

Smartwatches estimate heart rate (HR) with an optical signal called PPG. At rest it follows the
heartbeat well, but during movement the signal is distorted and the rhythm of the steps can be
mistaken for the pulse. This project uses the public dataset PPG-DaLiA to answer three questions:

1. How large is the error of wrist HR compared with ECG, by subject and by activity?
2. Can unreliable estimates be detected from the wrist alone, in a person never seen before?
3. How much does a short personal recalibration help, and for whom?

## Results

All results are on 15 adults, each one left out of the training in turn. The error is the mean
absolute error (MAE), computed for each subject and then averaged.

| Question | Main result |
|---|---|
| 1. Error | 7.55 bpm (95% CI 5.55 to 9.99), against 12.65 for a spectral baseline with the same memory |
| 2. Reliability | 5.33 bpm after rejecting 20% of the windows, against 6.31 when using movement only |
| 3. Recalibration | Five minutes at rest reduce the error by 0.14 bpm (95% CI -0.06 to 0.44), so there is no clear benefit |

### 1. The error depends on the activity and on the person

| Sitting | Working | Lunch | Driving | Transitions | Cycling | Walking | Table soccer | Stairs |
|---|---|---|---|---|---|---|---|---|
| 2.7 | 3.4 | 4.6 | 4.9 | 9.6 | 11.3 | 12.7 | 13.7 | 17.8 |

*MAE of the final model in bpm.*

The model improves on the baseline by 5.11 bpm (95% CI 2.68 to 7.49) and is better in 13 of 15
subjects. The error of a single subject goes from 3.2 to 20.1 bpm. The model pulls the estimates
towards the average person, so it tends to be too high in people with a slow heart and too low in
people with a fast one. The 95% limits of agreement with the ECG are -27.0 and +25.8 bpm, too wide
to replace an ECG on a single window.

![Agreement between wrist and ECG](results/figures/agreement_model_2.png)

### 2. Unreliable estimates can be recognised

A second model predicts the error of each estimate without using the ECG. It does better than a
rule based on movement only by 0.97 bpm (95% CI 0.61 to 1.49). This has a cost, because most of the
rejected windows come from movement. Only 44% of the windows on the stairs are kept, against 97%
while sitting.

![Error after rejecting unreliable windows](results/figures/reliability_curve.png)

### 3. A fixed personal offset is not enough

The correction is the median difference between ECG and wrist during a few minutes at rest.
8 of 15 subjects get slightly worse, and almost all of the average gain comes from one person.
In the subject with the largest error, the estimates at rest are already correct and the error
appears later, so a calibration at rest cannot see it. Replacing two of the five minutes with
movement gives the same result.

![Effect of a personal offset](results/figures/recalibration.png)

## Method

- **Data.** Wrist PPG (64 Hz) and accelerometer (32 Hz) from an Empatica E4, with HR from a chest
  ECG as the reference. The recordings are cut into 64,697 windows of 8 s, one every 2 s.
- **Baselines.** A constant HR, the strongest PPG frequency, and a spectral method that avoids the
  frequencies of the movement.
- **Model.** Gradient boosting on 26 features of rhythm, signal quality and movement. Six of them
  summarise the current window and the previous 30 s. Future windows are never used.
- **Validation.** Leave-one-subject-out. Every setting is chosen inside the training subjects, and
  the confidence intervals resample subjects, because overlapping windows are not independent.
- **Checks.** Tests on synthetic signals with a known HR, including tests that change the ECG of
  the left-out subject and verify that the estimates stay the same.

The details are in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md), which also says what was decided before
the results and what was added later.
Some comparisons were added after seeing the baseline results, and the plan says which ones.

## Limits

- The dataset has 15 adults and one session each. Nothing here can be concluded about children,
  growth or long-term use.
- The wrist PPG starts about 1.6 s later than the ECG in the 12 subjects where this could be
  measured. Correcting it lowers the error from 7.55 to 7.19 bpm and does not change the main
  comparison.
- The recording of subject S6 is incomplete (87.5 minutes).
- The model always chose the largest trees that were tried, so larger ones might work better.
- The recalibration tested here is a single offset, measured mostly at rest. Other forms of
  personalisation were not tested.
- The effects of activity and movement are not separated.

## Comparison with published work

The best network of Reiss et al. (2019) reaches 7.65 bpm on this dataset. The error here is
similar, but the paper does not clearly say whether future windows are used, so this is not a
claim of improvement. [BeliefPPG](https://arxiv.org/abs/2306.07730) reports 3.57 bpm and is
clearly more accurate. Rejecting uncertain windows was already studied on this dataset by BeliefPPG
and by [arXiv 2612.08719](https://arxiv.org/abs/2612.08719).

## How to reproduce

Tested with Python 3.14 on Windows. The dataset is not included.

1. Download [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) (2.7 GB) and save it as
   `data/ppg_dalia.zip`. 
2. Create the environment, extract the first zip and run the tests:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
tar -xf data\ppg_dalia.zip -C data
python -m pytest -q
```

3. Run the scripts in this order. `run_model` and `run_delay_check` are the slowest.

```powershell
python -m scripts.extract_data
python -m scripts.prepare_subjects
python -m scripts.plot_subject S1
python -m scripts.plot_spectra S1
python -m scripts.run_baselines
python -m scripts.build_features
python -m scripts.run_model
python -m scripts.run_validation
python -m scripts.run_delay_check
python -m scripts.run_reliability
python -m scripts.run_recalibration
```

| Folder | Content |
|---|---|
| `src/` | Methods |
| `scripts/` | Analyses, one script each |
| `tests/` | Tests on synthetic signals |
| `results/` | Tables and figures |

## Data and licence

The code is released under the MIT licence. The dataset is distributed by UCI under CC BY 4.0 and
is not part of this repository.

- Reiss, A., Indlekofer, I., & Schmidt, P. (2019). *PPG-DaLiA* [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C53890
- Reiss, A., et al. (2019). Deep PPG: Large-Scale Heart Rate Estimation with Convolutional
  Neural Networks. *Sensors*, 19(14), 3079.