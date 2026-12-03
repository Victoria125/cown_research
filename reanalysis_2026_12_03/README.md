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
