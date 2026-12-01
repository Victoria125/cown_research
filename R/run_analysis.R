# =====================================================================================
# Digital dermatitis transmission: runs the whole analysis in R and prints the tables.
# =====================================================================================
#
# Run from the project folder:   Rscript R/run_analysis.R
# Optional argument: a folder where the tables are also saved as CSV (used to compare with Python).
#
# Input (data/raw): the infection file (infectious data_NLAS2b.xlsx) and the PeDViS-BDD exposure
# files, one per value of mu, named mu_<value>_agent_exposure.csv. All the functions are in
# R/dd_functions.R, with a comment above each one that says what it does. Every line of code has
# two comment lines above it: what it does, and why it is done this way.

# Installs the readxl package if it is missing.
# It is the only package needed, to read the Excel infection file.
if (!requireNamespace("readxl", quietly = TRUE)) install.packages("readxl", repos = "https://cloud.r-project.org")
# Loads all the functions of the analysis.
# Keeping them in a separate file makes this script a short list of steps.
source(file.path("R", "dd_functions.R"))
# Wide lines and 4 significant digits when printing tables.
# Makes the tables easy to read in the terminal.
options(width = 200, digits = 4)

# The first argument after the script name: a folder to save the tables (NA if not given).
# Saving is optional; it is used by verify/compare_r.py to compare with Python.
out_dir <- commandArgs(trailingOnly = TRUE)[1]
# Saves a table as CSV in out_dir, only if a folder was given.
# One small helper avoids repeating the same if in every step.
save_table <- function(table, name) {
  # Writes the CSV when out_dir exists; does nothing otherwise.
  # row.names = FALSE keeps the CSV clean (no extra index column).
  if (!is.na(out_dir)) write.csv(table, file.path(out_dir, paste0(name, ".csv")), row.names = FALSE)
}

# Path of the infection file.
# file.path builds it with the right separator on any computer.
infection_file <- file.path("data", "raw", "infectious data_NLAS2b.xlsx")
# Reads the leg status of every cow per day.
# The base of all the tables below.
infection <- load_infection(infection_file)
# Reads the exposure of mu = 0.07.
# This is the file Gustavo sent first; the other mu are used in step 4.
exposure <- load_exposure(file.path("data", "raw", "mu_0.07_agent_exposure.csv"))

# ---- 1. merged daily file and weekly table (mu = 0.07)
# daily:  one row per cow per day, status + exposure (the merged file); NC is the original column
# weekly: one row per cow per Thursday assessment, exposure summed over the 7 days before
# Builds the merged daily file with Gustavo's NC column.
# load_file_nc gives his original NC, as he asked on 30 Nov.
daily <- build_daily(infection, exposure, load_file_nc(infection_file))
# Builds the weekly table (one row per cow per assessment).
# This is the unit of the regression.
weekly <- build_weekly(daily, exposure)
# Prints the number of cows, cow-days and new cases (per cow and per leg).
# A quick check that the data were read as expected.
cat("Cows:", length(unique(daily$Agent)), "| cow-days:", nrow(daily), "| new cases (cow):", sum(daily$C),
    "| new cases (leg):", sum(daily$Ct), "\n")
# Prints the number of at-risk weeks, and how many have the 7 days of exposure.
# Shows how many weeks are lost by requiring complete windows.
cat("At-risk weeks:", sum(weekly$S == 1), "| with the 7 days of exposure:", sum(weekly$S == 1 & weekly$complete), "\n\n")
# Saves the daily table (only if a folder was given).
# Used to compare with the Python version.
save_table(daily, "daily")
# Saves the weekly table (only if a folder was given).
# Used to compare with the Python version.
save_table(weekly, "weekly")

# ---- 2. original window (exposure of the 7 days just before the assessment)
# Fitted for three case definitions: min_healthy = number of healthy assessments required before
# a new case (1 = original definition; 2 and 3 do not count a lesion that only looked healed for
# one week). "7 days of exposure" uses only complete windows; "available days" sums what there is.
# dAIC_vs_constant < 0 would mean that the exposure explains the cases better than a constant risk.
# For each case definition (k = 1, 2, 3) and each kind of week, fits both models and keeps one row.
# lapply runs the same code for every combination; do.call(rbind, ...) stacks the rows.
case_definition <- do.call(rbind, lapply(1:3, function(k) {
  # Weekly table with this case definition.
  # min_healthy changes who counts as at risk.
  w <- build_weekly(daily, exposure, min_healthy = k)
  # For complete weeks and for available days.
  # Shows the effect of the missing exposure.
  do.call(rbind, lapply(c(TRUE, FALSE), function(complete) {
    # At-risk weeks with exposure.
    # These are the rows of the model.
    weeks <- at_risk_weeks(w, complete)
    # Fits the model with background.
    # The main model; it uses every week.
    bg <- fit_with_background(weeks)
    # Fits the model without background (the GLM of the paper).
    # Kept for comparison with the paper.
    nb <- fit_without_background(weeks)
    # One row of results for this combination.
    # dAIC compares with the constant-risk model (negative = the exposure helps).
    data.frame(min_healthy = k, weeks_used = if (complete) "7 days of exposure" else "available days",
               weeks = bg$weeks, cases = bg$cases, beta_without_background = nb$beta,
               beta = bg$beta, beta_low = bg$beta_low, beta_high = bg$beta_high, lambda0 = bg$lambda0,
               p_exposure = bg$p_exposure, dAIC_vs_constant = bg$aic - (-2 * null_loglik(weeks$C) + 2))
  }))
}))
# Prints the title of the table.
# Says which window and model the numbers are for.
cat("Original window (days 1-7 before the assessment), model with background\n")
# Prints the table without row numbers.
# row.names = FALSE keeps the print clean.
print(case_definition, row.names = FALSE)
# Saves the table (only if a folder was given).
# Used to compare with the Python version.
save_table(case_definition, "case_definition")

# ---- 3. delay between infection and visible lesion, estimated from the data
# For each case definition: the window is moved back from 0 to 21 days, the best delay is the
# one with the highest log-likelihood, p_corrected corrects for having tried 22 delays
# (permutation test), and the bootstrap by cow gives the uncertainty of the delay and of beta.
# The analysis is repeated without the three cows whose columns disagree in the infection file.
# The three cows whose LA/RA and S/I/NC columns disagree.
# The analysis is repeated without them to see if the result depends on them.
CONTRADICTORY_COWS <- c(2611, 2678, 4065)   # LA/RA and S/I/NC disagree in the infection file
# For each case definition, with and without those cows: delay profile, permutation test and bootstrap.
# do.call(rbind, ...) stacks the one-row summaries into one table.
delay <- do.call(rbind, lapply(1:3, function(k) {
  # At-risk weeks with the exposure of every delay (0 to 21 days), on the same rows.
  # The same rows for every delay make the log-likelihoods comparable.
  all_weeks <- weeks_by_delay(daily, exposure, k)
  # With all cows (FALSE) and without the three contradictory cows (TRUE).
  # Shows if the result depends on them.
  do.call(rbind, lapply(c(FALSE, TRUE), function(drop) {
    # Starts with all cows.
    # The if below removes the three cows when asked.
    w <- all_weeks
    # If the contradictory cows must be removed...
    # ... their rows are removed from the weeks and from the exposure matrix.
    if (drop) {
      # TRUE for the rows of the other cows.
      # %in% marks the rows of the three cows; ! inverts it.
      keep <- !w$weeks$Agent %in% CONTRADICTORY_COWS
      # Keeps the same rows in the weeks and in the exposure matrix.
      # drop = FALSE keeps the matrix a matrix even with one column.
      w <- list(weeks = w$weeks[keep, ], delays = w$delays, exp = w$exp[keep, , drop = FALSE])
    }
    # Delay profile and permutation test.
    # The main delay analysis.
    prof <- delay_profile(w)
    # Saves the profile of the original definition with all cows (only if a folder was given).
    # This is the profile shown in the delay figure.
    if (k == 1 && !drop) save_table(prof$profile, "delay_profile_k1")
    # One row: the definition, the filter, the summary and the bootstrap intervals.
    # cbind puts them side by side.
    cbind(min_healthy = k, without_contradictory_cows = drop, prof$summary, cow_bootstrap(w))
  }))
}))
# Prints the title of the table.
# Says what the delay means.
cat("\nDelay (days) between the exposure window and the assessment, estimated by maximum likelihood\n")
# Prints the delay table without row numbers.
# row.names = FALSE keeps the print clean.
print(delay, row.names = FALSE)
# Saves the table (only if a folder was given).
# Used to compare with the Python version.
save_table(delay, "delay")

# ---- 4. profile likelihood over mu, per cow and per leg
# One fit per exposure file in data/raw (one per value of mu), with the original window and with
# a delay of 16 days. The weeks are the same for every mu, so the log-likelihoods can be compared:
# the mu with the highest log-likelihood is the one that best explains the new cases. With only
# one file there is one point per line; the profile appears when the other files are added.
# Lists every exposure file in data/raw, named and sorted by mu.
# The profile uses whatever files are there, without a fixed list.
files <- exposure_files(file.path("data", "raw"))
# Fits both models for every mu, delay and unit.
# This is the slow step (a few minutes).
profile <- mu_profile(infection, files)
# Prints the title with the number of files.
# Shows at once if a file is missing.
cat("\nProfile over mu (", length(files), " exposure file(s)): log-likelihood per mu\n", sep = "")
# Prints the profile, sorted, with the most useful columns.
# A fixed order makes runs easy to compare.
print(profile[order(profile$unit, profile$delay, profile$model, profile$mu),
              c("unit", "delay", "model", "mu", "weeks", "cases", "beta", "lambda0", "loglik", "p_exposure")],
      row.names = FALSE)
# Saves the profile (only if a folder was given).
# Used to compare with the Python version.
save_table(profile, "profile_mu")
