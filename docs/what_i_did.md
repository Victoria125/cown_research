# Environmental transmission of digital dermatitis: what was done

Vitória Maia, visiting student with Gustavo Monti (Infectious Disease Epidemiology, Wageningen
University), October–December 2026. Data: second experiment (2024) at Dairy Campus, infection
file `infectious data_NLAS2b.xlsx` and PeDViS-BDD exposure for μ = 0.07.

## 1. Goal

Find the decay rate μ of the bacteria on the barn floor and the transmission rate β, following
Chang & de Jong (2023). Each PeDViS-BDD simulation gives the daily exposure of every cow for one
value of μ. For each μ, the exposure is merged with the weekly leg status, a transmission model is
fitted, and its log-likelihood is kept. The μ with the highest log-likelihood (the top of the
profile likelihood) is the most likely decay rate.

## 2. The merged daily file (the consolidated database)

One row per cow per day, with the exposure of that day and the status of the week. Files:
`data/processed/for_gustavo/daily_mu<μ>.xlsx`, one for each of the 26 values of μ of 2024, each
with a sheet that explains every column and a sheet with the checks below. Only the exposure
changes between the files; the status columns are the same.

Rules:

- **Status from LA and RA** (left and right back leg). The legs are checked on Thursdays and the
  status is kept until the next check, so it repeats on every day of the week.
- **New case (NC)**: the original NC column of the infection file, not recalculated. NC = 1 on
  every day of the week of a new case; the week after, the cow counts as infected (I). S + I + NC = 1.
- **Per leg**: S_legs, I_legs and NC_legs count the healthy, already infected and new legs (they add
  up to 2). Both legs get the same exposure.
- **A cow that is already infected on her first day** (for example, she came from another barn) has
  no previous status, so in the regression she is not at risk and cannot be a new case (12 cows). The
  NC column marks three of them as new (2941, 3370, 3733).
- **Exposure without status**: removed, because without status the cow cannot be used (missing
  data). 59 cows.
- **Status without exposure**: kept, with the exposure empty. 15 cows, 1,527 cow-days.
- **Repeated rows** in the infection file: removed (73). **Barn moves**: on the day a cow appears in
  two barns, the destination barn is kept (197 days).

Checks (all pass for μ = 0.07):

| Check | Result |
|---|---|
| Rows, cows, period | 15,850 cow-days, 272 cows, 30/05/2024 to 28/11/2024, 27 assessments |
| Leg status changes on a day that is not Thursday | 0 |
| S + I + NC = 1 and S_legs + I_legs + NC_legs = 2 | on every row |
| NC column | 1 empty day in the file (cow 3515, 25/09/2024, both legs healthy): set to 0; no day with NC = 1 while both legs are healthy |
| New cases | 46 weeks with NC = 1; 42 of them are cows healthy at the previous assessment (28 cows); 51 new legs |
| NC compared with the status recalculated from LA/RA | 99.84% of cow-days agree |

The NC column marks a week when any leg is new, also when a second leg of an already infected cow
becomes infected (cows 3150 and 3370). The four weeks with NC = 1 that are not a new case of a
healthy cow are three cows already infected on their first day (2941, 3370, 3733) and a leg switch
of cow 3370. These cows were not at risk, so they do not enter the cow-level regression: in every
at-risk week, NC is exactly the new case used in the regression. The one other difference is cow
2611, where NC is 1 on one day only (08/08/2024) while LA/RA say the new case lasts the whole week.

## 3. The transmission model

The legs are only checked weekly, so a new case can only be seen at an assessment. The unit of the
model is therefore one cow (or leg) at one assessment: at risk if healthy at the previous
assessment, new case if found infected, and the exposure summed over the 7 days before the
assessment. With daily rows, six of every seven days would have no new case only because nobody
looked.

Two versions of the model (Chang & de Jong 2023):

- **Without background**: p = 1 − exp(−β · exposure), the binomial GLM with cloglog link and offset
  log(exposure). A week with zero exposure cannot have a new case in this model.
- **With background**: p = 1 − exp(−(λ₀ · 7 + β · exposure)), where λ₀ is the daily risk that does
  not come from the floor (milking parlour, cows outside the study). Needed because about one third
  of the new cases had zero exposure in the week before. The test of β = 0 says if the exposure
  explains the new cases better than a constant risk.

Both are fitted per cow and per leg, by maximum likelihood, with 95% profile intervals.

## 4. Results so far (μ = 0.07)

| Analysis | Result |
|---|---|
| Original window (days 1–7 before the assessment) | With background, the best β is 0: the exposure does not explain the new cases better than a constant risk (1,965 weeks, 33 cases). |
| Window moved back, delay 0–21 days | Best delay 16 days (window from 17 to 23 days before the assessment), 95% interval 11–19 days. Corrected for trying 22 delays (300 permutations): p = 0.013, or 0.007 without the three cows with contradictory data. Bootstrap by cow: 11–19 days. |
| Stricter case definition | Two healthy assessments before a case: 17 days, p between 0.04 and 0.06 (it changes between runs). Three: only 16 cases, no effect. |
| Per leg, delay 16 days | β > 0, p = 0.0003 (not corrected for the choice of the delay). |

The delay agrees with experimental infections, where lesions appeared 14 to 18 days after
inoculation (Thomas et al. 2022, BMC Veterinary Research 18:238). It is an average over the
pathogens involved in DD. The result is promising but not final: few new cases, and half of the
repeated cases come after only one healthy assessment, so they may be the same lesion.

A barn-level exposure (one contamination level per barn, Chang & de Jong equations) was also
tried while waiting for the other μ files. As agreed in the meeting of 24 Nov, the analysis uses
the PeDViS-BDD exposure, which already accounts for where each cow walks in each barn.

## 5. Profile over μ (2024)

`src/profile.py` (Python) and `mu_profile()` (R) take every file named
`mu_<value>_agent_exposure.csv` in `data/raw`, and fit both models per cow and per leg, with the
original window and with the 16-day delay. The weeks are the same for every μ, so the
log-likelihoods can be compared. The 2023 and 2024 data are analysed separately.

Files of 2024 (Teams, folder Data sets/2024): 27 files, μ from 0 to 0.196 in steps of 0.007.
The file for μ = 0 has no exposure values (all NaN) and is left out; μ = 0.028 and 0.049 are
missing. The file for μ = 0.07 is identical to the one sent by e-mail.

**Result: the profile is flat.** Across the 26 values of μ, the log-likelihood changes by at most
0.023 (model with background) or 0.124 (without background), far less than the 1.92 needed to tell
two values apart. So with these files the data cannot choose a decay rate. The reason is that the
weekly exposures of different μ are almost exactly proportional: between μ = 0.007 and μ = 0.196
the correlation is 1.000 and the ratio is about 50 for every cow-week (48 to 53 in 90% of the
weeks). Changing μ only changes the scale of the exposure, β absorbs the scale, and the fit stays
the same. In the same way, the delay result does not depend on μ (p = 0.0013 for every μ, cow
level, before the correction for choosing the delay).

Section 6 shows that the 2023 files behave in the same way, and that in the files of both years
a larger μ makes old contamination last longer, which is the opposite of a decay rate.

How this was checked:

- **Proof (Lean 4, `verify/lean_math/FlatProfile.lean`)**: if the exposure of one μ is exactly k
  times the exposure of another (k > 0), the model reaches exactly the same log-likelihoods, with β
  divided by k, so the point of the profile is the same. This holds for any log-likelihood that
  depends on the exposure only through the weekly risk 7·λ₀ + β·E, including the one used here.
- **Numbers (`verify/flat_profile.py`)**: the profile varies by at most 0.023 / 0.124; the 1.92
  threshold is half the 95% quantile of a chi-square with 1 degree of freedom; the weekly exposures
  of all μ have correlation ≥ 0.9999 with μ = 0.007; multiplying the exposure by 50 gives the same
  log-likelihood and β / 50; the R version gives the same profile.
- **Negative control**: cases simulated with the true μ = 0.07 and about five times more cases
  (127 to 151) still give a flat profile with these files (variation ≤ 0.02). So the problem is the
  files, not the small number of cases.
- **Positive control**: with exposures whose shape changes with μ (barn-level model), cases
  simulated with μ = 0.05 give a clear peak (variation 16 to 31) at or next to 0.05. So the method
  finds μ when the exposure carries that information.

What the literature says:

- A flat profile likelihood is a sign of structural non-identifiability: the data cannot separate
  the parameters, whatever their amount. In environmental transmission models, shedding, decay and
  transmission are not jointly identifiable without detailed data on the contamination (Brouwer et
  al. 2018; Chang & de Jong 2023). When the decay is fast, the environmental route cannot be told
  apart from direct transmission, and only a combined rate is identifiable.
- Gamża et al. (2023, Scientific Reports) had the same problem with Campylobacter. The decay rate
  became identifiable from transmission data only with new experiments that varied when and where
  the animals were exposed.
- Survival of DD treponemes outside the host is of the order of days: up to 5–7 days in bedding
  materials (Bell et al. 2023), a median of 1 day and a maximum of 6 days in faeces. That is a
  half-life of hours to days, which these files do not cover if μ is per minute.

Ideas:

1. Fix the decay in the PeDViS-BDD code (keep e^(−μ), not 1 − e^(−μ), section 6) and make the
   exposure files again, with values of μ whose survival is hours to days.
2. Check that the new files are not proportional to each other before fitting
   (`verify/flat_profile.py` and `verify/mu_files.py` do this in a few minutes).
3. If there are floor or slurry samples with Treponema counts, they could identify the decay
   separately from transmission (Brouwer et al. 2018).
4. Report the transmission result conditional on μ: the delay of 16 days and β hold for every μ in
   these files.

## 6. The 2023 data, and how μ acts in the exposure files

Files of 2023 (Teams, folder Data sets/2023): the infection file `infected_daily.xlsx` and 99
exposure files, μ from 0.007 to 0.693 in steps of 0.007, plus three different files. The 2023
data are analysed separately from 2024, as agreed. Checked by `verify/mu_files.py` (12 checks,
all pass).

- **Infection file.** It is already in the daily format (one row per cow per day, with C, I and
  S): 170 cows, 23/02/2023 to 06/05/2023 (4 days missing). Only 7 new cases (a healthy cow
  found infected), in 5 cows; in 2024 there are 33. The status changes on Wednesdays and
  Fridays, not on one weekday.
- **Exposure files are cumulative.** In all 99 files the value of a cow never goes down in 72
  days: it is the exposure accumulated since the start of the experiment (as "exp = the
  accumulated exposure" in the e-mail of 16 Oct). The exposure of a day is the difference
  between two consecutive days. In 2024 the files give the value of each day.
- **Proportional again.** The weekly exposure of μ = 0.693 is about 4.9 times that of μ = 0.007
  (correlation 0.9999). With the cow-level model with background, the profile changes by 0.074
  between μ = 0.007 and 0.693, far from 1.92: flat, as in 2024, and with only 7 cases.
- **Three different files.** `mu_4.2e-06` gives daily values (not cumulative), is mostly zero,
  and is the only file that is not proportional to the others. `mu_0.7_agent_exposureT.csv` is
  broken: it grows without limit until it overflows (values up to 10^308 and infinite), see
  below. `mu_0.595_stable_exposure.csv` has six columns, a to f, whose sum follows the normal
  file of μ = 0.595 (correlation 0.993). Each column is the exposure accumulated in one part of
  the barns: a to c go up when the cow is in barns 60–62 (99.5% of the time), d to f when she is
  in barns 70–73 (93.6%); a goes up mostly in barn 60, d in barn 70 and f in barn 72.
- **The example file `daily000000007.xlsx`** (2023, sent on 16 Oct) does not match any 2023
  file: it comes from another run.

**How μ acts in the files.** Contamination left n minutes ago is worth D·f^n, where f is the
fraction that survives each minute. With a decay rate, f = e^(−μ), and a larger μ removes old
contamination faster. The files can tell which f was used: for very small values (old
contamination, log below −100), the slope of log(value at μ) against log(value at μ = 0.007) is
log f(μ) / log f(0.007). With f = e^(−μ) this slope would be μ / 0.007, above 1 (28 for
μ = 0.196). All exposure files were tested against μ = 0.007: the 98 other files of 2023
(μ = 0.014 to 0.693) and the 25 other files of 2024. In 2023 the slope is the one of
f = 1 − e^(−μ) for every one of the 98 files, with an error of at most 0.00032 (μ = 0.693, where
the standard error of the slope is 0.00031). In 2024 it is the one of f = 2(1 − e^(−μ)) for every
one of the 25 files, with an error of at most 0.00005. The other formulas miss by up to 0.065
(f = μ), 0.11 or 0.14 (the formula of the other year) and 28 to 99 (f = e^(−μ)). The file of
μ = 4.2e-06 could not be tested: it has only one value small enough. The slope, standard error
and error of every file are in `data/processed/mu_formula_check.parquet` and
`verify/report/mu_formula_check.md`. Some examples:

| | slope found (SE) | f = 1 − e^(−μ) | f = 2(1 − e^(−μ)) | f = e^(−μ) |
|---|---|---|---|---|
| 2023, μ = 0.070 | 0.5425 (0.0000) | 0.5426 | 0.4684 | 10 |
| 2023, μ = 0.693 | 0.1393 (0.0003) | 0.1396 | 0.0000 | 99 |
| 2024, μ = 0.070 | 0.4684 (0.0001) | 0.5426 | 0.4684 | 10 |
| 2024, μ = 0.196 | 0.2418 (0.0003) | 0.3476 | 0.2418 | 28 |

So each minute the code keeps 1 − e^(−μ) of the contamination (2023) or 2(1 − e^(−μ)) (2024),
the fraction that should disappear, instead of e^(−μ), the fraction that should survive. With
μ = 0.007 only 0.7% (2023) or 1.4% (2024) of the contamination is left after one minute, so the
bacteria die within minutes for every μ, the exposure of a day only depends on contacts a few
minutes apart, and μ only changes its size: this is why the profile is flat. It also explains why
making μ smaller, so that the bacteria live longer, did not help: in this code a smaller μ makes
them die faster. The file of μ = 4.2e-06 (f ≈ 0.000004, almost no contamination left after a
minute, so mostly zero) fits the same reading.

The broken "T" file confirms it, and shows that one step of the model is one minute: with
μ = 0.7, 2(1 − e^(−0.7)) = 1.007 is above 1, so the contamination grows every minute. Its log
should then go up by 1440 × log(1.007) = 9.8 per day, and in the file it goes up by 9.80 per day
(median). With one step per day it would go up by only 0.007.

The fix is in the PeDViS-BDD code: keep e^(−μ) of the contamination at each step (with μ per
minute), or e^(−μ/1440) (with μ per day, as in Chang & de Jong 2023), and make the files again.
The profile over μ can only work with files made after this fix.

## 7. Code and checks

Code: GitHub `Victoria125/cown_research`. The analysis exists in Python (`src/`) and in R
(`R/dd_functions.R` and `R/run_analysis.R`). Every line of code has two comment lines above it:
what it does and why it is done this way (English in R, Portuguese in Python).

```
python -m src.daily 0.07       merged daily file (Parquet)
python -m src.export 0.07      merged daily file for Excel, with columns and checks (any list of μ)
python -m src.profile          profile over μ for all exposure files in data/raw
python -m src.sensitivity      delay and case-definition analyses (about 20 minutes)
python -m verify.flat_profile  why the 2024 profile is flat, with negative and positive controls
python -m verify.mu_files      the 2023 files and how μ acts in the files of both years
Rscript R/run_analysis.R       the whole analysis in R
```

Checks: 57 automatic tests; the R version gives the same tables and estimates as Python (only the
permutation p-values differ a little, because the shuffles are random); an audit script checks
every step in another way (`verify/audit.py`); the Lean 4 proof in
`verify/lean_math/FlatProfile.lean` shows that proportional exposures give a flat profile.

## 8. Open questions

1. Whether the PeDViS-BDD code can be fixed (section 6) and the files made again, and whether μ
   should then be per minute or per day.
2. The units of β (new legs per unit of exposure, where exposure is the number of times a cow walks on
   a contaminated 10 × 10 cm cell).
3. Model per assessment week (as here) or per day.
4. Which columns are correct for cows 2611, 2678 and 4065, where LA/RA and S/I/NC disagree.
