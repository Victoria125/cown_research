# =====================================================================================
# Digital dermatitis transmission: all the functions of the analysis (R version).
# =====================================================================================
#
# This file only defines functions. R/run_analysis.R calls them in order. The same steps
# exist in Python (src/), and verify/compare_r.py checks that both give the same numbers.
# Only base R and the readxl package are used.
#
# Every line of code has two comment lines above it: what the line does, and why it is
# done this way.
#
# The analysis has five steps:
#
#   1. Read the raw files
#        load_infection()      leg status (LA, RA) per cow per day, from the infection file
#        load_exposure()       daily exposure per cow, from one PeDViS-BDD file (one value of mu)
#
#   2. Daily table: one row per cow per day (the merged file)
#        one_row_per_day()     removes repeated rows and decides the barn on barn-move days
#        add_status()          S, I, C/NC and the leg counts, comparing each day with the day before
#        build_daily()         joins status and exposure into one table
#
#   3. Weekly table: one row per cow per assessment (Thursday), the unit of the regression
#        exposure_window()     sums the exposure of the 7 days before each assessment (with a delay)
#        healthy_before()      was the cow healthy at the previous assessment(s)?
#        build_weekly()        builds the weekly table
#        at_risk_weeks()       keeps only the weeks in which the cow (or a leg) was at risk
#
#   4. Regression (Chang & de Jong 2023): probability that a healthy cow (or leg) becomes a
#      new case in the week
#        without background:  p = 1 - exp(-beta * exp)                  (the cloglog GLM of the paper)
#        with background:     p = 1 - exp(-(lambda0 * 7 + beta * exp))   (lambda0 = daily risk that
#                                                                         does not come from the floor)
#        fit_without_background(), fit_with_background(), fit_background_fast()
#
#   5. Delay between infection and visible lesion, and the profile likelihood over mu
#        weeks_by_delay(), delay_profile(), cow_bootstrap()   the delay analysis
#        exposure_files(), mu_profile()                       one fit per PeDViS-BDD file (per mu)
#
# Why weekly and not daily: the legs are only checked on Thursdays, so a new case can only be
# seen on a Thursday. With daily rows, six of every seven days would have "no new case" only
# because nobody looked, and the transmission rate would be wrong.

# Day of the week of the leg assessments: 4 is Thursday in as.POSIXlt()$wday (0 = Sunday).
# Kept in one place so every function uses the same day.
ASSESSMENT_WDAY <- 4   # Thursday in as.POSIXlt()$wday (0 = Sunday)
# Length of the exposure window in days.
# The legs are checked once a week, so the window covers the week between two assessments.
WINDOW_DAYS <- 7       # the exposure window covers 7 days, the time between two assessments
# Drop in log-likelihood that gives a 95% profile interval (half the 95% quantile of chi-square, 1 df).
# This is the standard rule for likelihood profile intervals (1.92).
CI_DROP <- qchisq(0.95, 1) / 2   # drop in log-likelihood that gives a 95% profile interval

# ------------------------------------------------------------------ 1. raw files

# Reads the infection file (infectious data_NLAS2b.xlsx).
# Input:  path to the Excel file.
# Output: one row per line of the file, with Agent (cow ID), barn, date, LA and RA
#         (left and right back leg: 0 = healthy, 1 = infected).
# The NC, S and I columns of the file are not used: the status is calculated again from LA and
# RA, so the same rules are used everywhere and the cases can also be counted per leg.
load_infection <- function(path) {
  # Reads the Excel sheet into a plain data frame.
  # readxl reads .xlsx directly; as.data.frame drops the tibble class so base R indexing works.
  raw <- as.data.frame(readxl::read_excel(path))
  # Keeps the five columns with clear names and types (ID -> Agent, Barn -> barn).
  # The same names as the exposure file, so the two tables can be joined.
  data.frame(Agent = as.integer(raw$ID), barn = as.integer(raw$Barn),
             date = as.Date(raw$date), LA = as.integer(raw$LA), RA = as.integer(raw$RA))
}

# Reads the original NC column of the infection file: the new case, repeated on every day of
# the week in which it was seen. Gustavo asked to use this column (30 Nov). One row per cow per day.
load_file_nc <- function(path) {
  # Reads the Excel sheet into a plain data frame.
  # Same reading as load_infection, so both see the same rows.
  raw <- as.data.frame(readxl::read_excel(path))
  # Keeps cow, date and NC, and removes repeated rows.
  # The file has repeated rows; unique() leaves one row per cow-day if they agree.
  nc <- unique(data.frame(Agent = as.integer(raw$ID), date = as.Date(raw$date), NC = raw$NC))
  # Stops if a cow still has two different NC values on the same day.
  # Then we would not know which value is right, so it is better to stop.
  if (anyDuplicated(nc[c("Agent", "date")])) stop("Different NC for the same cow on the same day")
  # Returns the table (the last value of a function is what it returns in R).
  # One row per cow-day, ready to be matched to the daily table.
  nc
}

# Reads one PeDViS-BDD exposure file (for example mu_0.07_agent_exposure.csv).
# Input:  path to the CSV file.
# Output: Agent, date and Exp = the exposure of the cow on that day (the column
#         "Contamination Load Droplet" at Tick 1440, the sum over the day).
load_exposure <- function(path) {
  # Reads the CSV, keeping the column names as they are (with spaces).
  # check.names = FALSE keeps "Contamination Load Droplet" instead of changing it to dots.
  raw <- read.csv(path, check.names = FALSE)
  # Keeps cow, date (day-month-year) and the exposure, with the short name Exp.
  # The explicit date format avoids reading 05-06 as 6 May.
  data.frame(Agent = as.integer(raw$Agent), date = as.Date(raw$Date, format = "%d-%m-%Y"),
             Exp = raw[["Contamination Load Droplet"]])
}

# ------------------------------------------------------------------ 2. daily table

# Helper: the value of the previous row of the same cow (NA on the first row of each cow).
# Used to compare each day with the day before. With n = 2, the value two rows before.
# The table must be sorted by Agent and date.
lag_by_cow <- function(x, agent, n = 1) {
  # Shifts the vector down by n rows (the first n become NA).
  # This puts the value of the row before next to each row.
  out <- c(rep(NA, n), x[seq_len(length(x) - n)])
  # Sets NA where the row n places before belongs to another cow (or does not exist).
  # Without this, the first day of a cow would be compared with the last day of the previous cow.
  out[c(rep(NA, n), agent[seq_len(length(agent) - n)]) != agent | seq_along(x) <= n] <- NA
  # Returns the shifted vector.
  # Same length as x, so it can be used next to the original column.
  out
}

# Cleans the infection file so there is exactly one row per cow per day.
# - Exact repeated rows are removed.
# - On a barn-move day the cow appears in two barns. The destination barn is kept: the barn of
#   the next day without a move. The day is marked in barn_move.
# Stops with an error if LA/RA differ for the same cow and day, or if a move has no clear destination.
one_row_per_day <- function(infection) {
  # Removes the exact repeated rows.
  # The infection file has 73 of them.
  df <- unique(infection)
  # Sorts by cow and date.
  # Everything below compares a day with the next or previous one of the same cow.
  df <- df[order(df$Agent, df$date), ]
  # Text key "cow date" for each row.
  # Used to group the rows of the same cow-day.
  key <- paste(df$Agent, df$date)
  # The distinct leg statuses per cow-day.
  # If a cow-day has more than one, the file is contradictory.
  legs <- unique(df[c("Agent", "date", "LA", "RA")])
  # Stops if a cow has two different LA/RA readings on the same day.
  # Continuing would hide a contradiction inside the merged file.
  if (anyDuplicated(legs[c("Agent", "date")])) stop("Different LA/RA for the same cow on the same day")

  # Number of different barns of each cow-day (1, or 2 on a move day).
  # tapply applies the count to each group of rows with the same key.
  n_barns <- tapply(df$barn, key, function(b) length(unique(b)))
  # One row per cow-day (the first of each pair).
  # duplicated(key) is TRUE for the second row of a cow-day.
  days <- df[!duplicated(key), ]
  # Marks the days on which the cow appears in two barns.
  # Looks up the barn count of each remaining row by its key.
  days$barn_move <- as.vector(n_barns[paste(days$Agent, days$date)]) > 1

  # destination = barn of the next day without a move (fill backwards within the cow)
  # Starts with NA on move days and the barn on all other days.
  next_barn <- ifelse(days$barn_move, NA, days$barn)
  # Goes backwards through the rows.
  # Going backwards lets each NA take the value of the next row, which is already filled.
  for (i in rev(seq_len(nrow(days) - 1))) {
    # Fills an NA with the barn of the next row, but only if it is the same cow.
    # This gives the barn of the next day without a move.
    if (is.na(next_barn[i]) && days$Agent[i] == days$Agent[i + 1]) next_barn[i] <- next_barn[i + 1]
  }
  # Positions of the move days.
  # which() turns the TRUE/FALSE vector into row numbers.
  moved <- which(days$barn_move)
  # Checks that each move has a destination and that it is one of the two barns of that day.
  # A destination that the cow did not visit that day would mean the rule does not work.
  ok <- !is.na(next_barn[moved]) &
    paste(days$Agent[moved], days$date[moved], next_barn[moved]) %in% paste(df$Agent, df$date, df$barn)
  # Stops if any move failed the check.
  # It is better to stop than to choose a barn without a reason.
  if (!all(ok)) stop("Barn move without a clear destination")
  # Writes the destination barn on the move days.
  # The rest of the analysis sees the cow in the barn she moved to.
  days$barn[moved] <- next_barn[moved]
  # Resets the row names to 1, 2, 3, ...
  # Old row names would be confusing after removing rows.
  rownames(days) <- NULL
  # Returns one row per cow per day.
  # This is the input of add_status().
  days
}

# Calculates the status columns, comparing each day with the previous observed day of the same cow.
#   INFECTED  1 if any leg is infected
#   S         1 if no leg is infected (susceptible)
#   C         1 only on the day a healthy cow is first seen infected (rule of the e-mail of 16 Oct)
#   I         infected and not C
#   Ct        number of legs that became infected that day
#   NC_calc   1 on every day of the week in which the new case was seen (the week goes from one
#             Thursday to the day before the next). It is used to check the original NC column of
#             the infection file, which build_daily() keeps as NC.
#   NC_legs   number of new legs, repeated over that week
#   S_legs, I_legs   number of healthy legs, and of infected legs that are not new
#   at_risk, legs_at_risk   healthy on the previous day (cow / number of legs)
# Rules for the cases the e-mail does not cover:
#   - first day of a cow: there is no day before, so it is never a new case; a cow that is
#     already infected on her first day (for example, she came from another barn) counts as I;
#   - a second leg of a cow that was already infected, or a leg switch on the same day: a new
#     leg (Ct = 1, NC_legs = 1) but not a new cow case (C = 0, NC = 0);
#   - a cow that heals goes back to S and can be a new case again later.
add_status <- function(df) {
  # Sorts by cow and date.
  # Every comparison below is with the previous day of the same cow.
  df <- df[order(df$Agent, df$date), ]
  # INFECTED = 1 if either leg is infected.
  # This is the definition in Gustavo's e-mail.
  df$INFECTED <- as.integer(df$LA == 1 | df$RA == 1)
  # Date of the previous row of the same cow.
  # Used to measure gaps in the sequence of days.
  prev_date <- lag_by_cow(df$date, df$Agent)
  # Left leg on the previous row of the same cow.
  # Used to find new left legs.
  prev_la <- lag_by_cow(df$LA, df$Agent)
  # Right leg on the previous row of the same cow.
  # Used to find new right legs.
  prev_ra <- lag_by_cow(df$RA, df$Agent)
  # Infection status on the previous row of the same cow.
  # Used to decide who was at risk.
  prev_inf <- lag_by_cow(df$INFECTED, df$Agent)

  # First day of each cow: there is no previous row.
  # On that day a change cannot be seen, so it is never a new case.
  df$first_day <- is.na(prev_inf)
  # Days since the previous row of the cow (1 = consecutive days).
  # Shows the gaps; lag_by_cow loses the Date class, so as.Date restores it.
  df$days_since_prev <- as.integer(df$date - as.Date(prev_date, origin = "1970-01-01"))
  # At risk = healthy on the previous day.
  # Only a cow that was healthy can become a new case.
  df$at_risk <- !is.na(prev_inf) & prev_inf == 0            # healthy on the previous day
  # Number of legs (0, 1 or 2) that were healthy on the previous day.
  # These are the legs that can become new cases in the leg-level analysis.
  df$legs_at_risk <- as.integer(!is.na(prev_la) & prev_la == 0) + as.integer(!is.na(prev_ra) & prev_ra == 0)
  # C = 1 when a cow at risk is infected today.
  # Rule of the e-mail of 16 Oct: the new case is the change from healthy to infected.
  df$C <- as.integer(df$at_risk & df$INFECTED == 1)
  # I = infected but not a new case.
  # So each infected cow-day is either C or I, never both.
  df$I <- as.integer(df$INFECTED == 1 & df$C == 0)
  # S = 1 when the cow is healthy.
  # With C and I, S + C + I = 1 on every row.
  df$S <- 1L - df$INFECTED
  # N = 1 on every row.
  # Gustavo uses N as the number of animals in the row, which is always one cow.
  df$N <- 1L
  # Ct = number of legs that changed from healthy to infected today (0, 1 or 2).
  # Also catches the second leg of a cow that was already infected, which C does not.
  df$Ct <- as.integer(df$LA == 1 & !is.na(prev_la) & prev_la == 0) +
    as.integer(df$RA == 1 & !is.na(prev_ra) & prev_ra == 0)

  # weekly status: a week starts on each Thursday and on the first day of the cow, and the
  # new case seen at the start of the week is repeated on all its days
  # cumsum gives each week its own number, which is used to group its days.
  week <- cumsum(as.POSIXlt(df$date)$wday == ASSESSMENT_WDAY | df$first_day)
  # Repeats the C of the first day of the week on all days of that week.
  # This is the format Gustavo asked for in the meeting (new case over the whole week).
  df$NC_calc <- ave(df$C, week, FUN = function(x) x[1])
  # Repeats the Ct of the first day of the week on all days of that week.
  # Same idea per leg, for the leg-level analysis.
  df$NC_legs <- ave(df$Ct, week, FUN = function(x) x[1])
  # Healthy legs: 2 minus the infected legs.
  # LA and RA are 0 or 1, so this gives 0, 1 or 2.
  df$S_legs <- 2L - df$LA - df$RA
  # Infected legs that are not new this week.
  # Removing the new legs makes S_legs + I_legs + NC_legs = 2 on every row.
  df$I_legs <- df$LA + df$RA - df$NC_legs
  # Resets the row names to 1, 2, 3, ...
  # Old row names would be confusing after sorting.
  rownames(df) <- NULL
  # Returns the table with all status columns.
  # build_daily() adds the exposure and chooses the final columns.
  df
}

# The merged file: one row per cow per day, with the status and the exposure of that day.
# Input:  the infection table, one exposure table (one value of mu) and, optionally, the original
#         NC column (load_file_nc). Without it, NC is NA.
# Output: the columns of daily000000007.xlsx plus the helper and weekly-status columns.
# Cows that only have exposure (no status) are left out, because without status they cannot be
# used (missing data). Cow-days without exposure keep Exp = NA. The one empty day of the NC
# column (both legs healthy) becomes 0.
build_daily <- function(infection, exposure, nc = NULL) {
  # One row per cow-day, with all the status columns.
  # The infection file is the base, because without status a row cannot be used.
  daily <- add_status(one_row_per_day(infection))
  # Text key "cow date" for each daily row.
  # match() below uses it to find the same cow-day in the other tables.
  key <- paste(daily$Agent, daily$date)
  # Adds the exposure of the same cow and day (NA when the exposure file has no value).
  # match() keeps every status row, like a left join.
  daily$Exp <- exposure$Exp[match(key, paste(exposure$Agent, exposure$date))]
  # Starts NC as empty.
  # It stays empty if the original NC column is not given.
  daily$NC <- NA_integer_
  # If the original NC column was given...
  # ... it replaces the empty NC.
  if (!is.null(nc)) {
    # Takes the NC of the same cow and day from the infection file.
    # Gustavo asked to use his own NC column (30 Nov).
    daily$NC <- as.integer(nc$NC[match(key, paste(nc$Agent, nc$date))])
    # Sets the empty NC values to 0.
    # The only empty day has both legs healthy, so 0 is the only possible value.
    daily$NC[is.na(daily$NC)] <- 0L
  }
  # Returns the columns in a fixed order: first those of Gustavo's example, then the extra ones.
  # A fixed order gives the same file layout for every mu.
  daily[c("Agent", "barn", "date", "Exp", "LA", "RA", "INFECTED", "C", "I", "S", "N", "Ct",
          "barn_move", "first_day", "days_since_prev", "at_risk", "legs_at_risk",
          "NC", "NC_calc", "S_legs", "I_legs", "NC_legs")]
}

# ------------------------------------------------------------------ 3. weekly table

# Sums the exposure of each cow over a 7-day window before each date.
# delay = 0:  days 1 to 7 before the assessment (the assessment day itself is not included).
# delay = 16: days 17 to 23 before the assessment, and so on.
# Input:  vectors agent and date (the assessments), the exposure table, the delay in days.
# Output: exp = the sum, exp_days = how many of the 7 days have a value (7 = complete window).
# The sum uses the whole exposure file, so days on which the cow is missing from the infection
# file still count.
exposure_window <- function(agent, date, exposure, days = WINDOW_DAYS, delay = 0) {
  # Text key "cow date" for each row of the exposure file.
  # Built once, so the loop below only has to look values up.
  exp_key <- paste(exposure$Agent, exposure$date)
  # Running sum of the exposure, one per assessment, starting at 0.
  # Filled day by day in the loop.
  total <- numeric(length(agent))
  # Number of days with a value, one per assessment.
  # Tells if the window is complete (7 days).
  n <- integer(length(agent))
  # Goes through the days of the window: delay + 1 to delay + 7 days before the assessment.
  # A loop over 7 days is simple and exact (no rounding residue of a running sum).
  for (lag in (delay + 1):(delay + days)) {
    # Exposure of each cow on that day before the assessment (NA if missing).
    # match() finds the row of the same cow on date - lag.
    v <- exposure$Exp[match(paste(agent, date - lag), exp_key)]
    # Marks the assessments that have a value on that day.
    # Missing days are not added and not counted.
    has <- !is.na(v)
    # Adds the value of that day to the sum.
    # Only where there is a value, so NA does not spoil the sum.
    total[has] <- total[has] + v[has]
    # Counts the day for the assessments that had a value.
    # TRUE counts as 1 when added to an integer.
    n <- n + has
  }
  # A window without any value gets NA instead of 0.
  # 0 would wrongly say that the cow had no exposure.
  total[n == 0] <- NA
  # Returns the sum and the number of days.
  # One row per assessment, in the same order as the input.
  data.frame(exp = total, exp_days = n)
}

# Was the cow healthy at the `min_healthy` previous checks? The checks are the Thursdays and the
# first day of the cow. min_healthy = 1 means "healthy at the previous assessment" (the original
# definition). min_healthy = 2 asks for two healthy assessments in a row, so that a lesion that
# only looked healed for one week is not counted as a new case.
healthy_before <- function(daily, min_healthy) {
  # Marks the check days: Thursdays and the first day of each cow.
  # The status only changes on these days, so they are enough to look back.
  is_check <- as.POSIXlt(daily$date)$wday == ASSESSMENT_WDAY | daily$first_day
  # Keeps only the check days.
  # Looking back one row now means looking back one assessment.
  checks <- daily[is_check, ]
  # Starts by saying every check was healthy before.
  # The loop below removes those that were not.
  healthy <- rep(TRUE, nrow(checks))
  # For j = 1 to min_healthy previous checks...
  # ... all of them must be healthy.
  for (j in seq_len(min_healthy)) {
    # Infection status j checks before, for the same cow.
    # lag_by_cow with n = j looks j rows back.
    prev <- lag_by_cow(checks$INFECTED, checks$Agent, j)
    # Keeps TRUE only if that earlier check exists and was healthy.
    # A missing earlier check (start of the data) is not counted as healthy.
    healthy <- healthy & !is.na(prev) & prev == 0
  }
  # Result for every daily row, FALSE by default.
  # Only the Thursdays become rows of the weekly table, so other days do not matter.
  out <- rep(FALSE, nrow(daily))
  # Writes the result of the check days in their places.
  # is_check gives the positions of the check rows.
  out[is_check] <- healthy
  # Returns one TRUE/FALSE per daily row.
  # build_weekly() turns it into S.
  out
}

# The weekly table: one row per cow per assessment (Thursday), the unit of the regression.
#   S = 1 if the cow was at risk (healthy at the previous assessment), C = new case at this
#   assessment, legs_at_risk / Ct = the same per leg, exp = exposure summed over the window,
#   exp_days = days with exposure in the window, complete = all 7 days have exposure.
# Stops with an error if a leg changes status on a day that is not Thursday, because the weekly
# model assumes that the status only changes at the assessments.
build_weekly <- function(daily, exposure, min_healthy = 1, delay = 0) {
  # Sorts by cow and date.
  # The comparisons with the previous day need this order.
  daily <- daily[order(daily$Agent, daily$date), ]
  # Left leg on the previous day of the same cow.
  # Used to find days on which a leg changed.
  prev_la <- lag_by_cow(daily$LA, daily$Agent)
  # Right leg on the previous day of the same cow.
  # Same reason as for the left leg.
  prev_ra <- lag_by_cow(daily$RA, daily$Agent)
  # Marks the Thursdays.
  # They are the assessment days.
  thursday <- as.POSIXlt(daily$date)$wday == ASSESSMENT_WDAY
  # Days (not the first of a cow) on which LA or RA changed.
  # The first day has nothing to compare with, so it is left out.
  changed <- !daily$first_day & (daily$LA != prev_la | daily$RA != prev_ra)
  # Stops if any change happened on a day that is not Thursday.
  # The weekly table assumes changes only at the assessments; otherwise cases would be missed.
  if (any(changed & !thursday)) stop("Leg status changed outside the assessment day")

  # S = 1 if the cow was healthy at the min_healthy previous assessments.
  # min_healthy = 1 is the original definition; more is the stricter one.
  daily$S <- as.integer(healthy_before(daily, min_healthy))
  # Keeps the Thursdays that are not the first day of the cow, with the columns of the model.
  # Each is an assessment with an earlier assessment to compare with.
  weekly <- daily[thursday & !daily$first_day, c("Agent", "barn", "date", "S", "C", "legs_at_risk", "Ct")]
  # Adds the exposure summed over the window before each assessment.
  # cbind works because exposure_window() returns the rows in the same order.
  weekly <- cbind(weekly, exposure_window(weekly$Agent, weekly$date, exposure, delay = delay))
  # Marks the weeks with all 7 days of exposure.
  # The main analysis uses only complete weeks, so the exposure is not underestimated.
  weekly$complete <- weekly$exp_days == WINDOW_DAYS
  # Resets the row names to 1, 2, 3, ...
  # Old row names would be confusing after filtering.
  rownames(weekly) <- NULL
  # Returns the weekly table.
  # One row per cow per assessment.
  weekly
}

# Keeps the weeks that can enter the regression: at risk and with exposure.
# unit = "cow": the cow was healthy before (S = 1). unit = "leg": at least one leg was healthy.
# complete = TRUE keeps only the weeks with all 7 days of exposure.
at_risk_weeks <- function(weekly, complete = TRUE, unit = "cow") {
  # Who is at risk: a healthy cow (S = 1) or at least one healthy leg.
  # Only those that were healthy can become a new case.
  at_risk <- if (unit == "cow") weekly$S == 1 else weekly$legs_at_risk > 0
  # At risk and with at least one day of exposure.
  # A week without any exposure says nothing about the effect of exposure.
  keep <- at_risk & weekly$exp_days > 0
  # If asked, also requires the 7 days of exposure.
  # Incomplete weeks would have their exposure underestimated.
  if (complete) keep <- keep & weekly$complete
  # Returns the chosen weeks.
  # These are the rows of the model.
  weekly[keep, ]
}

# ------------------------------------------------------------------ 4. regression

# Number of new cases and number of units at risk in each week.
# Per cow: C new cases out of 1 cow. Per leg: Ct new legs out of legs_at_risk healthy legs; both
# legs of a cow get the same exposure (meeting of 24 Nov).
cases_and_trials <- function(weeks, unit = "cow") {
  # Per cow: cases C out of 1; per leg: new legs Ct out of the healthy legs.
  # The binomial model with n = 1 or 2 counts each leg with the exposure of the cow.
  if (unit == "cow") list(case = weeks$C, n = rep(1, nrow(weeks))) else list(case = weeks$Ct, n = weeks$legs_at_risk)
}

# Binomial log-likelihood of the model: `case` new cases out of `n` units at risk, each with
# probability p = 1 - exp(-h), where h = lambda0 * 7 + beta * exp is the risk of the week.
loglik <- function(lambda0, beta, case, exp, n = 1) {
  # Risk of each week: background over 7 days plus beta times the exposure.
  # This is the model of Chang & de Jong with a background rate.
  h <- lambda0 * WINDOW_DAYS + beta * exp
  # Cases times log(p) minus the units without a case times h (which is -log(1 - p)).
  # expm1 keeps the precision of 1 - e^-h when h is small; only rows with cases enter log(p).
  sum(case[case > 0] * log(-expm1(-h[case > 0]))) - sum((n - case) * h)
}

# Log-likelihood of the model with only a constant risk (no exposure): the reference to say if
# the exposure explains anything.
null_loglik <- function(case, n = 1) {
  # Share of new cases among the units at risk (the best p with a constant risk).
  # n + 0 * case turns a single n = 1 into a vector of the right length.
  rate <- sum(case) / sum(n + 0 * case)
  # Binomial log-likelihood with that share.
  # The base the model with exposure is compared with.
  sum(case) * log(rate) + sum(n - case) * log(1 - rate)
}

# The GLM of the paper: binomial with cloglog link and offset log(exp), so that
# p = 1 - exp(-beta * exp). Only weeks with exp > 0, because with exp = 0 this model says that
# a new case is impossible. Returns beta with its 95% profile interval and the log-likelihood.
fit_without_background <- function(weeks, unit = "cow") {
  # Keeps the weeks with exposure above zero.
  # Without background, a case in a week with no exposure would have probability zero.
  used <- weeks[weeks$exp > 0, ]
  # Cases and units at risk of those weeks.
  # Works for cows and for legs.
  y <- cases_and_trials(used, unit)
  # Fits the GLM: cases and non-cases, cloglog link, offset log(exposure), only an intercept.
  # This is exactly the model of the paper; the intercept is log(beta).
  fit <- glm(cbind(y$case, y$n - y$case) ~ 1 + offset(log(used$exp)), family = binomial(link = "cloglog"))
  # Log-likelihood at the fitted beta, with our own function.
  # The same function is used for the interval and in the Python version, so the numbers agree.
  ll <- loglik(0, exp(unname(coef(fit)[1])), y$case, used$exp, y$n)
  # The fitted log(beta) (the intercept of the GLM).
  # unname drops the "(Intercept)" label.
  log_beta <- unname(coef(fit)[1])
  # Function that is positive inside the 95% interval and zero at its edges.
  # uniroot finds the zeros, which are the interval limits.
  above <- function(lb) loglik(0, exp(lb), y$case, used$exp, y$n) - (ll - CI_DROP)
  # Returns one row with the results, in the same format as the other model.
  # The interval limits are searched up to 20 log units on each side of the estimate.
  data.frame(model = "without background", unit = unit, weeks = nrow(used), cases = sum(y$case),
             beta = exp(log_beta),
             beta_low = exp(uniroot(above, c(log_beta - 20, log_beta), tol = 1e-10)$root),
             beta_high = exp(uniroot(above, c(log_beta, log_beta + 20), tol = 1e-10)$root),
             lambda0 = NA, loglik = ll, aic = -2 * ll + 2, p_exposure = NA)
}

# The model with background, fitted by maximum likelihood (lambda0 >= 0, beta >= 0). Fast
# version used in the delay analysis, the permutations and the bootstrap: it returns only the
# estimates. The log-likelihood is concave in (lambda0, beta), so there is a single maximum.
fit_background_fast <- function(case, exp, n = 1) {
  # Turns a single n = 1 into a vector of the right length.
  # Adding 0 * case keeps n when it is already a vector.
  n <- n + 0 * case
  # Share of new cases among the units at risk.
  # Used to put the parameters on a scale near 1.
  rate <- sum(case) / sum(n)
  # lambda0 of the model without exposure (all risk in the background).
  # It is the unit of lambda0 inside the optimiser.
  lambda_null <- -log(1 - rate) / WINDOW_DAYS
  # Log-likelihood of the model without exposure.
  # If the fit does not beat it, the best beta is 0.
  null <- null_loglik(case, n)
  # Weekly risk of the model without exposure.
  # Multiplies the rescaled parameters back to the real risk.
  h_scale <- lambda_null * WINDOW_DAYS
  # Exposure divided by its mean (mean 1).
  # Numbers near 1 help the optimiser converge.
  x <- exp / mean(exp)            # exposure with mean 1, so both parameters are near 1
  # Marks the weeks with at least one case.
  # Only they enter the log(p) term.
  pos <- case > 0
  # Negative log-likelihood of the rescaled parameters p[1] (background) and p[2] (exposure).
  # optim minimises, so the sign is flipped.
  fn <- function(p) {
    # Risk of each week with the rescaled parameters.
    # Same model as loglik(), on a more stable scale.
    h <- h_scale * (p[1] + p[2] * x)
    # Minus the log-likelihood.
    # expm1 keeps the precision when h is small.
    -(sum(case[pos] * log(-expm1(-h[pos]))) - sum((n - case) * h))
  }
  # Gradient of fn (its derivatives in p[1] and p[2]).
  # Giving the exact gradient makes L-BFGS-B fast and precise.
  gr <- function(p) {
    # Risk of each week with the rescaled parameters.
    # Needed for the derivative.
    h <- h_scale * (p[1] + p[2] * x)
    # Derivative of each week's term with respect to h.
    # case / (e^h - 1) for the cases, minus the units without a case.
    dh <- ifelse(pos, case / expm1(h), 0) - (n - case)
    # Chain rule: times h_scale, and times x for the exposure parameter; sign flipped.
    # Returns the two derivatives as a vector.
    -h_scale * c(sum(dh), sum(dh * x))
  }
  # Minimises with the gradient and with limits: background > 0 and beta >= 0.
  # L-BFGS-B accepts limits, so beta can be exactly 0.
  fit <- optim(c(1, 0.1), fn, gr, method = "L-BFGS-B", lower = c(1e-9, 0),
               control = list(factr = 10, pgtol = 1e-10, maxit = 500))
  # If the exposure does not improve the fit (or beta is 0), use the model without exposure.
  # The small margin (1e-9) avoids calling a rounding gain an improvement.
  if (-fit$value <= null + 1e-9 || fit$par[2] <= 0) {
    # Returns the model with background only: beta = 0.
    # This is the exact solution in that case.
    return(c(loglik = null, lambda0 = lambda_null, beta = 0))
  }
  # Returns the log-likelihood and the parameters on the original scale.
  # Undoes the rescaling: times lambda_null, and times h_scale divided by the mean exposure.
  c(loglik = -fit$value, lambda0 = fit$par[1] * lambda_null, beta = fit$par[2] * h_scale / mean(exp))
}

# The model with background, with the 95% profile interval of beta and the test of beta = 0
# against the constant risk (likelihood ratio, one-sided because beta >= 0).
# p_exposure small = the exposure explains the new cases better than a constant risk.
fit_with_background <- function(weeks, unit = "cow") {
  # Cases and units at risk.
  # Works for cows and for legs.
  y <- cases_and_trials(weeks, unit)
  # The cases as a vector.
  # A short name for the lines below.
  case <- y$case
  # The units at risk as a vector.
  # A short name for the lines below.
  n <- y$n
  # The exposure as a vector.
  # A short name for the lines below.
  exp <- weeks$exp
  # Maximum likelihood estimates.
  # The fast fit gives the estimates; the interval is added below.
  est <- fit_background_fast(case, exp, n)
  # Log-likelihood without exposure.
  # The base of the test of beta = 0.
  null <- null_loglik(case, n)
  # Likelihood ratio statistic (never negative).
  # Measures how much the exposure improves the fit.
  lr <- max(2 * (est[["loglik"]] - null), 0)
  # Best log-likelihood with beta fixed, choosing lambda0.
  # This is the profile of beta; optimize searches log(lambda0) between -25 and 5.
  profile <- function(beta) {   # best log-likelihood with beta fixed
    # Maximises over log(lambda0) with beta fixed and returns the best value.
    # A one-dimensional search is enough because beta is fixed.
    optimize(function(log_l0) loglik(exp(log_l0), beta, case, exp, n), c(-25, 5), maximum = TRUE, tol = 1e-10)$objective
  }
  # Function that is positive inside the 95% interval and zero at its edges.
  # uniroot finds the zeros, which are the interval limits.
  above <- function(beta) profile(beta) - (est[["loglik"]] - CI_DROP)
  # The estimated beta.
  # A short name for the lines below.
  beta <- est[["beta"]]
  # Lower limit: 0 if beta is 0 or if 0 is already inside the interval; otherwise the zero between 0 and beta.
  # beta cannot be negative, so the interval starts at 0 at most.
  low <- if (beta == 0 || above(0) > 0) 0 else uniroot(above, c(0, beta), tol = 1e-14)$root
  # Starts the search for the upper limit at beta.
  # max with 1e-12 avoids starting at zero, where doubling would not move.
  high <- max(beta, 1e-12)
  # Doubles until outside the interval.
  # Then the upper limit is between high / 2 and high.
  while (above(high) > 0) high <- high * 2
  # Finds the exact upper limit between the last value inside and the first outside.
  # uniroot needs an interval with opposite signs, which the loop guaranteed.
  high <- uniroot(above, c(max(beta, high / 2), high), tol = 1e-14)$root
  # Returns one row with the results, in the same format as the other model.
  # p_exposure uses half the chi-square tail because beta = 0 is on the edge (beta >= 0).
  data.frame(model = "with background", unit = unit, weeks = length(case), cases = sum(case),
             beta = beta, beta_low = low, beta_high = high, lambda0 = est[["lambda0"]],
             loglik = est[["loglik"]], aic = -2 * est[["loglik"]] + 4, p_exposure = pchisq(lr, 1, lower.tail = FALSE) / 2)
}

# ------------------------------------------------------------------ 5. delay and profile over mu

# Delay analysis, step 1: the at-risk weeks with the exposure window of each delay (0 to 21
# days). Only weeks that have exposure for every delay are kept, so the log-likelihoods of the
# different delays are calculated on the same rows and can be compared.
weeks_by_delay <- function(daily, exposure, min_healthy, delays = 0:21) {
  # Weekly table with the original window.
  # The rows (cow, assessment, case) are the same for every delay; only the window moves.
  base <- build_weekly(daily, exposure, min_healthy = min_healthy)
  # Keeps the weeks at risk, with cow, date and case.
  # Only these rows enter the model.
  base <- base[base$S == 1, c("Agent", "date", "C")]
  # Exposure window of each delay for these weeks.
  # lapply gives one table per delay.
  windows <- lapply(delays, function(L) exposure_window(base$Agent, base$date, exposure, delay = L))
  # Keeps the weeks that have exposure for every delay.
  # Reduce with & combines the conditions of all delays.
  keep <- Reduce(`&`, lapply(windows, function(w) w$exp_days > 0))
  # Returns the weeks, the delays and a matrix of exposure (one column per delay).
  # The matrix lets the next functions fit every delay with apply().
  list(weeks = base[keep, ], delays = delays, exp = sapply(windows, function(w) w$exp[keep]))
}

# Delay analysis, step 2: fits the model with background for every delay and takes the delay
# with the highest log-likelihood (the best delay), with its 95% profile interval.
# Because the best delay is chosen by the data, chance alone could find a good delay. So the
# p-value is corrected with a permutation test: the new cases are shuffled between the weeks
# (n_perm times), the whole search over the delays is repeated, and p_corrected is the share
# of shuffles that give a result as strong as the real data.
delay_profile <- function(w, n_perm = 300, seed = 1) {
  # The cases (the same for every delay).
  # A short name for the lines below.
  case <- w$weeks$C
  # Log-likelihood without exposure.
  # The base of the likelihood ratio.
  null <- null_loglik(case)
  # Fits the model for every delay (one column of the exposure matrix each).
  # t() turns the result into one row per delay.
  fits <- t(apply(w$exp, 2, function(e) fit_background_fast(case, e)))
  # Table of the profile: delay, estimates and likelihood ratio.
  # One row per delay.
  prof <- data.frame(delay = w$delays, fits, lr = 2 * (fits[, "loglik"] - null))
  # Row of the best delay.
  # which.max gives the position of the highest log-likelihood.
  best <- which.max(prof$loglik)
  # The delays within 1.92 of the best.
  # They form the 95% profile interval of the delay.
  inside <- prof$delay[prof$loglik >= prof$loglik[best] - CI_DROP]
  # The highest likelihood ratio over all delays.
  # The observed statistic of the corrected test.
  observed <- max(prof$lr)

  # Fixes the random numbers.
  # The test gives the same result every time it runs.
  set.seed(seed)
  # Number of shuffles at least as strong as the data.
  # This count gives the p-value.
  beat <- 0
  # Repeats n_perm times.
  # 300 shuffles give a p-value with a precision of about 0.003.
  for (i in seq_len(n_perm)) {
    # Shuffles which weeks are cases.
    # Breaks the link between exposure and case and keeps the number of cases.
    perm <- sample(case)
    # Log-likelihood without exposure for the shuffled cases.
    # Equal to the original (same number of cases), but calculating it keeps the code clear.
    perm_null <- null_loglik(perm)
    # The best likelihood ratio over all delays for the shuffled cases.
    # Taking the maximum over all delays corrects for choosing the best delay.
    lr_perm <- max(apply(w$exp, 2, function(e) 2 * (fit_background_fast(perm, e)[["loglik"]] - perm_null)))
    # Counts the shuffle if it is as strong as the data.
    # The small margin avoids missing ties because of rounding.
    if (lr_perm >= observed - 1e-9) beat <- beat + 1
  }
  # Returns the profile and a one-row summary.
  # p_corrected adds 1 above and below so it is never exactly 0.
  list(profile = prof,
       summary = data.frame(weeks = length(case), cases = sum(case), best_delay = prof$delay[best],
                            delay_low = min(inside), delay_high = max(inside), beta = prof$beta[best],
                            lr = observed, p_best_delay = pchisq(observed, 1, lower.tail = FALSE) / 2,
                            p_corrected = (beat + 1) / (n_perm + 1)))
}

# Delay analysis, step 3: the weeks of the same cow are not independent, so the uncertainty of
# the delay and of beta comes from a bootstrap that resamples whole cows, chooses the delay
# again and re-estimates beta in each sample.
cow_bootstrap <- function(w, n_boot = 200, seed = 2) {
  # The list of cows, without repeats.
  # The bootstrap draws from this list.
  cows <- unique(w$weeks$Agent)
  # For each cow, the row numbers of her weeks.
  # split() groups the row numbers by cow, so each draw is fast.
  rows_of <- split(seq_len(nrow(w$weeks)), w$weeks$Agent)
  # The cases.
  # A short name for the lines below.
  case <- w$weeks$C
  # Fixes the random numbers.
  # The bootstrap gives the same result every time.
  set.seed(seed)
  # Repeats n_boot times and keeps the best delay and beta of each draw.
  # replicate runs the block many times; t() gives one row per draw.
  res <- t(replicate(n_boot, {
    # Draws cows with replacement and collects all the rows of each drawn cow.
    # Drawing whole cows respects the dependence between weeks of the same cow.
    idx <- unlist(rows_of[as.character(sample(cows, replace = TRUE))], use.names = FALSE)
    # A draw without any case cannot be fitted.
    # It returns NA and is removed below.
    if (sum(case[idx]) == 0) return(c(NA, NA))
    # Fits the model for every delay in this draw.
    # Choosing the delay again in each draw includes the uncertainty of that choice.
    fits <- apply(w$exp[idx, , drop = FALSE], 2, function(e) fit_background_fast(case[idx], e))
    # Best delay of this draw.
    # which.max gives the column of the highest log-likelihood.
    best <- which.max(fits["loglik", ])
    # Returns the best delay and its beta.
    # These are the two numbers whose spread gives the intervals.
    c(w$delays[best], fits["beta", best])
  }))
  # Removes the draws without any case.
  # They have NA and would spoil the percentiles.
  res <- res[!is.na(res[, 1]), ]
  # Returns the 95% bootstrap intervals of the delay and of beta.
  # unname drops the "2.5%" labels that quantile() adds.
  data.frame(boot = nrow(res),
             delay_boot_low = unname(quantile(res[, 1], 0.025)), delay_boot_high = unname(quantile(res[, 1], 0.975)),
             beta_boot_low = unname(quantile(res[, 2], 0.025)), beta_boot_high = unname(quantile(res[, 2], 0.975)))
}

# The PeDViS-BDD exposure files in a folder, one per value of mu, named
# mu_<value>_agent_exposure.csv. Returns the file paths, named by mu and sorted by mu.
exposure_files <- function(folder) {
  # Lists the files whose names follow the pattern.
  # full.names gives the whole path, ready to read.
  paths <- list.files(folder, pattern = "^mu_.+_agent_exposure\\.csv$", full.names = TRUE)
  # Takes the value of mu out of each file name.
  # sub() keeps only the part between "mu_" and "_agent_exposure.csv".
  mus <- sub("^mu_(.+)_agent_exposure\\.csv$", "\\1", basename(paths))
  # Names each path by its mu.
  # Then a file can be found by its mu, like files[["0.07"]].
  paths <- setNames(paths, mus)
  # Returns the paths sorted by the numeric value of mu.
  # Sorting as text would put "0.14" before "0.7".
  paths[order(as.numeric(mus))]
}

# Profile likelihood over mu: for each exposure file (each mu) and each delay and unit, the
# merged file, the weekly table and both models. The weeks are the same for every mu (only the
# weeks that have the 7 days of exposure in every file), so the log-likelihoods can be compared:
# the mu with the highest log-likelihood is the one that best explains the new cases.
mu_profile <- function(infection, files, delays = c(0, 16), units = c("cow", "leg")) {
  # a file without any exposure value (only NaN, like mu = 0.0 in 2024) is left out
  # Checks each file: TRUE if every exposure value is missing.
  empty <- vapply(files, function(f) all(is.na(load_exposure(f)$Exp)), logical(1))
  # Prints which files were left out.
  # So nobody thinks a mu disappeared by mistake.
  if (any(empty)) message("Left out, no exposure values: mu = ", paste(names(files)[empty], collapse = ", "))
  # Keeps only the files with exposure.
  # An empty file cannot be fitted.
  files <- files[!empty]
  # List of weekly tables, one per mu and delay.
  # Built first, so the weeks can be matched across mu afterwards.
  weekly <- list()
  # For each mu...
  # ... reads its exposure and builds its tables.
  for (mu in names(files)) {
    # Reads the exposure file of this mu.
    # Only the exposure changes between mu; the status is the same.
    exposure <- load_exposure(files[[mu]])
    # Builds the merged daily table for this mu.
    # The weekly table is built from it.
    daily <- build_daily(infection, exposure)
    # Builds the weekly table for each delay.
    # Delay 0 is the original window; 16 is the best delay found before.
    for (L in delays) weekly[[paste(mu, L)]] <- build_weekly(daily, exposure, delay = L)
  }
  # List of result rows.
  # Joined into one table at the end.
  rows <- list()
  # For each delay...
  # ... the profile is built separately.
  for (L in delays) {
    # ... and each unit (cow or leg).
    # The two analyses Gustavo asked for.
    for (unit in units) {
      # At-risk weeks of each mu.
      # One table per mu, in the order of the files.
      weeks <- lapply(names(files), function(mu) at_risk_weeks(weekly[[paste(mu, L)]], unit = unit))
      # The weeks (cow and date) present for every mu.
      # Reduce with intersect keeps only the keys common to all tables.
      keys <- Reduce(intersect, lapply(weeks, function(w) paste(w$Agent, w$date)))
      # Keeps only the common weeks, sorted by cow and date.
      # The same rows in the same order make the log-likelihoods comparable.
      weeks <- lapply(weeks, function(w) { w <- w[paste(w$Agent, w$date) %in% keys, ]; w[order(w$Agent, w$date), ] })
      # Weeks with exposure above zero for every mu.
      # The model without background uses only these, the same set for every mu.
      positive <- Reduce(`&`, lapply(weeks, function(w) w$exp > 0))
      # Fits both models for each mu.
      # Each fit is one point of the profile.
      for (i in seq_along(files)) {
        # Label with the mu and the delay.
        # Added to each result row to know where it came from.
        label <- data.frame(mu = as.numeric(names(files)[i]), delay = L)
        # Fits the model with background and stores the row with its label.
        # length(rows) + 1 appends at the end of the list.
        rows[[length(rows) + 1]] <- cbind(fit_with_background(weeks[[i]], unit), label)
        # Fits the model without background on the positive weeks and stores the row.
        # Kept next to the other model to compare them.
        rows[[length(rows) + 1]] <- cbind(fit_without_background(weeks[[i]][positive, ], unit), label)
      }
    }
  }
  # Joins all result rows into one table.
  # do.call(rbind, ...) stacks the list of one-row tables.
  do.call(rbind, rows)
}
