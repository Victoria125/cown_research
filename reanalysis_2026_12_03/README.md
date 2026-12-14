# Independent reanalysis — 3 December 2026

This is a consolidated, standalone Python reference on a separate branch, not a replacement of the earlier R/Python pipeline or a modification of PeDViS-BDD. The public repository contains code and high-level aggregate findings only; raw data, individual records, internal WUR documents and the detailed research report are not committed.

## Run locally with authorised data
    cd reanalysis_2026_12_03
    python -m pip install -r requirements.txt
    python -m pytest -q
    python run_analysis.py /path/to/data/raw
    python run_analysis.py /path/to/data/raw --year 2023

Expected private input: infectious data_NLAS2b.xlsx and 2024 mu_*_agent_exposure.csv files in raw/, with 2023/infected_daily.xlsx and 2023 exposure files in raw/2023/. Generated results are local. Do not publish individual records. 2023 intentionally reports coverage only, given the low event count under this strict selection.

## Methods and cautions
- Exact step integration of dE/dt = phi I - mu E, using the one-day shedding standardisation of Chang & de Jong (2023), doi:10.1016/j.epidem.2023.100672. mu is per day for reconstructed models; spatial export units remain unconfirmed.
- Complete recorded status and dose intervals, susceptible at start and until the assessment endpoint. Thursdays in 2024; provisional Friday-to-Wednesday calendar in 2023. Conflicting 2023 Date/Tick row omitted. Consecutive cumulative differences for 2023 are provisional; do not assume first snapshot is a daily increment. 2024 exposure treated as daily. The special 4.2e-06 file is outside the analysed grid.
- Source-resolved farm/barn histories; total equals own plus external. Denominator is recorded group size, not a confirmed census. Ambiguous barn assignments use the prior unambiguous recorded barn only if compatible; uncertain group-days interrupt history. Clean/equilibrium initial conditions and seven-day warmup are assumptions. No claim to recover own-source exposure from spatial totals.
- Separate prior recorded infection from exposure. Integrated hazard H = lambda_R * duration + beta * external dose + gamma * own residual dose. P = 1-exp(-H). This is an exploratory extension, not an approved replacement for the environmental-only offset GLM. Fit nonnegative coefficients and check the projected gradient. A case with no hazard support is reported as an error, never silently dropped. The environmental-only specification needs explicit feasibility checks for zero-dose events (covered by earlier reference audit).
- Use identical risk intervals for each compared model and mu. Five folds by recipient cow and a chronological split; conditional on recorded source histories, not external prospective validation. No p-values or confirmed incubation period.

## Reproduced local results
The consolidated scripts were executed on both years: 2024 has 2011 eligible intervals/39 cases and 1610 common intervals/29 cases; 2023 has 88 common intervals/one case. The history-only vs constant hazard log-likelihoods in 2024 were -125.1914 and -145.2214 respectively (twice log-likelihood difference 40.0599, descriptive, not a calibrated test). Adding external dose contributes little after controlling history; the spatial profile remains essentially flat. History is recorded, not lifetime clinical history. The 50-fold scale difference remains unexplained. No simulator error or causal effect is established.

Ten consolidated model tests passed locally. R and Lean 4 were not executed. The previous R and Python code is preserved for comparison; integration and independent R cross-check remain pending.


## Meeting diagnostic (7 December; local)
Run `python meeting_diagnostics.py /path/to/data/raw`. It produces aggregate model/coverage comparisons, keeping zero-dose events in the denominator. A zero-dose case makes the pure environmental model impossible (log-likelihood minus infinity); the script does not delete that observation or replace zero by an arbitrary epsilon. Compare common samples directly; each model-specific complete sample is descriptive and cannot be compared by raw log-likelihood across models. The subgroup without prior *recorded* infection is exploratory, not proven first infection. The diagnostics do not modify spatial exports or establish causal relationships.

## Additional sensitivity suite (7 December)
Run `python extended_diagnostics.py /path/to/data/raw --out local_results/sensitivity`.
This suite keeps aggregate outputs local: complete cow and single-foot risk windows with
one, two or three recorded healthy assessments, common-sample delays of 0/7/16 days,
retrospective hypothetical source onset (not a prediction), initial load/warm-up and
recorded-cow denominator sensitivity, export proportionality and scale invariance,
NC agreement, zero-dose event timing, a descriptive cow-cluster bootstrap of the history association, and 2023 calendar alternatives (counts only).
An independently solved scalar score equation cross-checks the pure farm-model fit.
The optimizer now uses a constrained fallback when L-BFGS-B fails the projected
gradient check. Every successful fit still passes the nonnegative KKT check.
No real source attribution, spatial area, exact time of onset, or spatial parameter
units are inferred from the aggregate exports. The per-foot analyses share a cow-level
exposure and are descriptive; no independence or calibrated significance is claimed.

## Response to supervisor feedback (7 December)
Run `python feedback_diagnostics.py /path/to/data/raw --out local_results/feedback`.
It aligns observed daily spatial exposures at -7 through +7 relative to a new
recorded detection and contrasts complete case intervals with noncase intervals
on the same assessment dates. Noncase fractions are weighted by case counts
per week. Post-detection values are used solely to describe timing, not to
predict the already observed event. The source breakdown uses the reconstructed
farm/barn models only. All generated tables are aggregate and kept local.

## Daily clinical summaries and interval-censored timing (8 December)
Run `python daily_interval_diagnostics.py /path/to/data/raw --out local_results/daily_interval`.
This extension preserves the primary weekly analysis and is restricted to 2024,
using the spatial export labelled mu=0.07 and clean-initialised reconstructed
farm/barn exposures. It provides daily recorded prevalence, NC flags, consecutive
cow-level and foot-level transitions, and weekday summaries. Repeated carried
clinical statuses are not independent daily examinations or incident events.
The loose endpoint sensitivity permits missing intermediate clinical status but
requires known healthy and known final assessments and no recorded intermediate
infection. It does not impute clinical or exposure values.

For each eligible complete exposure interval, daily integrated hazard is
h_j = lambda_history + beta * x_j. For a detected transition the interval
likelihood is 1-exp(-sum(h_j)); for no transition it is exp(-sum(h_j)).
The conditional event-day weights are exp(-sum_{k<j}(h_k))*(1-exp(-h_j))
divided by 1-exp(-sum(h_j)). This is the existing additive weekly hazard
expressed in daily steps, **not independently identified infection dates**.
It assumes a single first event in the interval and does not model an
unobserved infection/recovery cycle or an explicit detection delay.
Both common and model-specific complete samples are reported; compare likelihoods
across models only for the same sample. No additional biological observations are
created. Three focused unit tests: `python -m unittest -v test_daily_interval`.
Local results: 15,850 recorded cow-days, 285 NC flags, 39 consecutive cow onsets,
47 foot onsets (25 left, 22 right). Endpoint sensitivity yields 2,145 intervals/42
events versus 2,011/39 in the strict analysis. Spatial-only coverage expands
from 1,802/31 to 1,925/33; the three-model common sample remains 1,610/29.

### Exploratory numerical embeddings (both years)

Run `python embedding_diagnostics.py RAW_DIRECTORY --out OUTPUT_DIRECTORY`.
Each eligible cow interval is represented by six numerical features (recorded
history, previous positive days, previous observation days, same-barn
infected-other-cow presence, spatial exposure, recorded movement). PCA projects
to two dimensions. Complete intervals only; no missing exposure is imputed.
The 2023 embedding is descriptive; 2024 compares history only, all six features,
and two PCA components using held-out cows and forward-time splits. Scaling,
PCA and logistic regression are refitted in every training split. This is a
small exploratory benchmark, not external validation; the PCA model did not
outperform the history baseline. Raw data and individual embeddings are not
exported.

### Recovery of clinical events across missing observation days

Run `python gap_recovery_diagnostics.py RAW_DIRECTORY --out OUTPUT_DIRECTORY`.
The original consecutive-day estimates remain unchanged. The additional
next-observed endpoint definition counts 7 cow and 10 foot transitions in
2023; 42 cow and 51 foot transitions in 2024. An observed healthy start and
positive end define an interval with unknown onset, never a filled-in day.
For the provisional 2023 assessment calendar, a separate sensitivity allows
the next recorded day (within one day) if a scheduled observation is absent,
regardless of outcome. This yields 843 intervals and 7 events with complete
spatial exposure at mu=0.07. 2024 exact assessment endpoints give 2,145
clinical intervals/42 events, 1,925/33 with spatial dose, 1,610/29 common.
Nine 2024 events lack full spatial windows in all 27 exports. Individual
event audit CSVs suffixed LOCAL contain cow IDs and should stay private.
The original common-sample model fits and embedding results have not been refitted on
the expanded samples; do not compare the descriptive counts as independent
daily clinical trials.

### Available-exposure strata (2024)
Run `python available_exposure_models.py RAW_DIRECTORY --out OUTPUT_DIRECTORY`.
All 2,145 endpoint intervals and 42 events remain in the likelihood: spatial
dose for 1,925/33, farm proxy fallback for 206/8, history only for 14/1
(or barn fallback for 185/8, history only for 35/1). Each stratum has its
own baseline, history is a shared additive term, and exposure coefficients
are separate by source type. This is exploratory; missing spatial dose is
never estimated or treated as observed zero. The fallback proxy describes
modelled source exposure, not a reconstruction of individual spatial dose.

### Clinical detections including first-observation positives

Run `python clinical_detection_diagnostics.py RAW --out clinical_detection_results`.
The descriptive detection cohort includes a positive first observation at its
recorded date and every subsequent observed healthy-to-positive transition,
including gaps. This gives 11 / 54 cow-level detections and 14 / 63 foot-level
detections in 2023 / 2024, respectively. Unique ever-positive cows are 6 / 34.
First-observation positives do not enter the susceptible-onset likelihood because
no preceding susceptible observation or valid exposure risk interval is known.
They remain contamination sources and clinical-history observations.

### Multi-barn records (9 December)
Run `python reanalysis_2026_12_03/multibarn_diagnostics.py /path/to/private/raw --out /path/to/results`.
Keep exact duplicate multiplicity for audit, not as independent outcomes. Retain all distinct barn memberships per cow-day. Compare possible same-day co-presence (count each other positive cow once if barn sets intersect) with equal allocation (intersection size divided by the product of the two set sizes). Neither measures contact or duration. The 2024 source has 73 extra identical rows (4 positive), 197 multi-barn cow-days across 104 cows (14 positive cow-days across 7 cows). With 2,145 endpoint intervals and 42 events, complete co-presence coverage expands from 1,711/35 to 2,011/39; 134/3 remain incomplete due to missing intermediate clinical records. On the common expanded sample of 2,011/39, history logL -163.838, history+possible -163.665, history+equal-weight -163.629. In-sample, exploratory. No additional clinical detections are created. 2023 has no exact duplicates or multi-barn days and coverage unchanged. The Date/Tick conflict remains handled separately.

### Follow-up from the 9 December discussion

The multi-barn fits now report AIC = 2k - 2 logL and BIC = k log(n) - 2 logL,
where k is the number of fitted coefficients and n is the number of cow risk
intervals. Compare only models fitted to the same response and observations.
On the 2024 expanded common sample (2,011 intervals, 39 new cases), the
history-only, possible co-presence and equal-allocation models have AIC
331.676, 333.331 and 333.258; BIC 342.889, 350.150 and 350.077, respectively.
These are descriptive interval-level criteria; repeated observations within
cows and boundary estimates warrant caution. The simplest model is preferred
by both criteria.

Use epidemiological terminology: new cases are recorded healthy-to-positive
changes; initial positives are prevalent at first recorded observation; prior
recorded infection concerns recurrence. The supplied daily clinical status is
carried forward between inspections, not a daily examination. Recorded days
mean days present in the dataset before the interval, not days examined.
ROC-AUC is discrimination, not classification accuracy.

The strict historical Date/Tick and fixed-weekday filters are retained here
for reproducibility, not as agreed clinical criteria. The supervisor clarified
that exported Tick does not identify an inspection or infection time. Planned
follow-up: use actual inspection dates if available and their true interval
lengths, reconstruct infectious status and compare barn memberships under a
hypothetical 16-day detection delay (without treating it as proven onset),
validate across years without training on the test year, investigate simulator
units/scale differences with the programmer, and optionally compare PCA and
mixed-data MDS. These extensions have not been implemented or validated in
this snapshot. The newer reanalysis is Python; the existing R implementation
covers the earlier pipeline and is not a verified equivalent of every new
diagnostic.
