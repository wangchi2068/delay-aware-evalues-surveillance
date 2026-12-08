#!/usr/bin/env Rscript
# Official-implementation comparators on the RKI panel (surveillance 1.27.0).
#
#   farringtonFlexible : quasi-Poisson Farrington with the 2/3-power transform
#   bodaDelay          : Bayesian delay-adjusted outbreak detection (delay=TRUE)
#   boda               : Bayesian exceedance without delay (reference)
#
# Held-out and development windows match the paper:
#   dev      = 2021-08-14 .. 2022-12-31   (indices 131 .. 634, 0-based)
#   held-out = 2023-01-01 .. 2024-11-30   (indices 635 .. 1334, 0-based; 1-based 636 .. 1335)
#
# IMPORTANT: the alarm slot of the returned sts covers only `range`, not the whole series,
# so every write places the vector at the offset (range_start - 1).
#
# Outputs (out_dir): one K x T 0/1 matrix per method/parameter, plus meta.json.
# Usage: Rscript run_official.R <data_dir> <out_dir> [sections]   sections = farrington,controls,nomin,boda
# Requires R (tested 4.4.3 via conda-forge) with surveillance 1.27.0 and jsonlite.
# The input CSVs are written by `python experiment/code/r_official.py export` (deva/experiments/r_official.py).

suppressPackageStartupMessages(library(surveillance))

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[1] else "."
out_dir <- if (length(args) >= 2) args[2] else file.path(data_dir, "out")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

dates <- as.Date(readLines(file.path(data_dir, "dates.csv")))
K <- 16L
Tt <- length(dates)

read_state <- function(i, d) {
  as.matrix(read.csv(file.path(data_dir, sprintf("prov_d%d.csv", d)), header = FALSE))[i, ]
}

write_alarms <- function(mat, name) {
  f <- file.path(out_dir, sprintf("alarms_%s.csv", name))
  write.table(mat, f, sep = ",", row.names = FALSE, col.names = FALSE)
  cat(sprintf("  wrote %s: alarms total=%d heldout=%d\n", basename(f),
              sum(mat), sum(mat[, 636:1335])))
}

# ------------------------------------------------------------------ farringtonFlexible
# b=1 is the only reference-years setting the 1355-day series supports; w=2 is the short
# local window used in the paper. The range must start after 370 so the reference epochs
# exist (365 and 366 both fail with "some reference time points did not exist").
run_farrington <- function(alpha, b = 1, w = 2, range_start = 370L, no_periods = 7L, prov = 7L,
                           limit54 = c(5, 4)) {
  out <- matrix(0L, K, Tt)
  t0 <- Sys.time()
  n_fail <- 0L
  for (i in seq_len(K)) {
    s <- sts(observed = matrix(read_state(i, prov), ncol = 1),
             start = c(2021, as.integer(format(dates[1], "%j"))),
             frequency = 365, epoch = dates)
    r <- tryCatch(
      farringtonFlexible(s, control = list(
        range = range_start:(Tt - 1), b = b, w = w, alpha = alpha,
        trend = TRUE, powertrans = "2/3", reweight = TRUE,
        limit54 = limit54, noPeriods = no_periods, pastWeeksNotIncluded = w,
        populationOffset = FALSE
      )),
      error = function(e) { cat("  farrington error state", i, ":", conditionMessage(e), "\n"); NULL }
    )
    if (is.null(r)) { n_fail <- n_fail + 1L; next }
    v <- as.integer(r@alarm[, 1])
    v[is.na(v)] <- 0L
    # alarm slot is aligned to `range`, not to the full series
    out[i, range_start:(range_start + length(v) - 1)] <- v
  }
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  cat(sprintf("farrington alpha=%.3f b=%d w=%d noPeriods=%d prov=d%d limit54=(%d,%d) secs=%.1f fails=%d alarms=%d\n",
              alpha, b, w, no_periods, prov, limit54[1], limit54[2], secs, n_fail, sum(out)))
  list(alarms = out, secs = secs, n_fail = n_fail, range_start = range_start)
}

# ------------------------------------------------------------------ bodaDelay / boda
make_triangle <- function(i) {
  inc <- matrix(0, Tt, 8L)
  prev <- rep(0, Tt)
  for (d in 0:7) {
    cur <- read_state(i, d)
    inc[, d + 1] <- cur - prev
    prev <- cur
  }
  rownames(inc) <- as.character(dates)
  inc
}

run_boda_delay <- function(i, alpha = 0.05, b = 1, range_start = 380L) {
  tri <- make_triangle(i)
  # bodaDelay validates that the triangle rows sum to the observed slot
  obs <- rowSums(tri)
  s <- sts(observed = matrix(obs, ncol = 1),
           start = c(2021, as.integer(format(dates[1], "%j"))),
           frequency = 365, epoch = dates,
           control = list(reportingTriangle = list(n = tri)))
  r <- tryCatch(
    bodaDelay(s, control = list(
      range = range_start:(Tt - 1), b = b, w = 3, alpha = alpha,
      trend = TRUE, delay = TRUE, limit54 = c(5, 4), pastAberrations = FALSE
    )),
    error = function(e) { conditionMessage(e) }
  )
  if (is.character(r)) return(list(err = r, alarms = NULL))
  v <- as.integer(r@alarm[, 1]); v[is.na(v)] <- 0L
  list(err = NA_character_, alarms = v, range_start = range_start)
}

run_boda_plain <- function(i, alpha = 0.05, b = 1, range_start = 380L) {
  s <- sts(observed = matrix(read_state(i, 7), ncol = 1),
           start = c(2021, as.integer(format(dates[1], "%j"))),
           frequency = 365, epoch = dates)
  r <- tryCatch(
    boda(s, control = list(range = range_start:(Tt - 1), b = b, w = 3,
                           alpha = alpha, trend = TRUE)),
    error = function(e) { conditionMessage(e) }
  )
  if (is.character(r)) return(list(err = r, alarms = NULL))
  v <- as.integer(r@alarm[, 1]); v[is.na(v)] <- 0L
  list(err = NA_character_, alarms = v, range_start = range_start)
}

run_bayes_all <- function(fn, label, alpha = 0.05) {
  out <- matrix(0L, K, Tt)
  t0 <- Sys.time()
  ok <- 0L; errs <- character(0)
  for (i in seq_len(K)) {
    cat(sprintf("  %s state %d/%d\n", label, i, K))
    r <- fn(i, alpha = alpha)
    if (is.null(r$alarms)) { errs <- c(errs, sprintf("state%d: %s", i, r$err)); next }
    rs <- r$range_start
    out[i, rs:(rs + length(r$alarms) - 1)] <- r$alarms
    ok <- ok + 1L
  }
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  cat(sprintf("%s secs=%.1f ok=%d/%d alarms=%d\n", label, secs, ok, K, sum(out)))
  if (length(errs)) cat("  errors:\n   ", paste(head(errs, 6), collapse = "\n    "), "\n")
  list(alarms = out, secs = secs, ok = ok, errors = errs)
}

# ------------------------------------------------------------------ driver
meta <- list(
  surveillance_version = as.character(packageVersion("surveillance")),
  R_version = R.version.string,
  dev = c(131, 635), heldout = c(635, 1335), T = Tt, K = K,
  note = "alarm vectors are aligned to their control$range offset"
)
# A run of a subset of sections keeps the timing records of earlier runs into the same out_dir.
meta_file <- file.path(out_dir, "meta.json")
old_meta <- if (file.exists(meta_file)) jsonlite::fromJSON(meta_file, simplifyVector = FALSE) else list()

cat("\n== farringtonFlexible ==\n")
meta$farrington <- if (!is.null(old_meta$farrington)) old_meta$farrington else list()
if (!is.null(old_meta$bodaDelay)) meta$bodaDelay <- old_meta$bodaDelay
if (!is.null(old_meta$boda)) meta$boda <- old_meta$boda
for (a in (if ("farrington" %in% (if (length(args) >= 3) strsplit(args[3], ",")[[1]] else "farrington")) c(0.001, 0.01, 0.05, 0.1) else numeric(0))) {
  r <- run_farrington(a)
  write_alarms(r$alarms, sprintf("farringtonFlexible_alpha_%s", a))
  meta$farrington[[sprintf("alpha_%s", a)]] <- list(secs = r$secs, n_fail = r$n_fail,
                                                    range_start = r$range_start)
}

# Roadmap 3.2 / review M11 control rows: lag-0 provisional input (no 7-day mechanical blind spot) and
# no minimum-count rule. The roadmap writes limit54 = c(0, 0); surveillance 1.27.0 rejects a zero period
# ("cases >= 0 and period > 0"), so the rule is switched off with a zero case threshold, limit54 = c(0, 4)
# (an alarm is never suppressed for having fewer than 0 cases in the last 4 periods).
sections <- if (length(args) >= 3) strsplit(args[3], ",")[[1]] else c("farrington", "controls", "nomin", "boda")
if ("controls" %in% sections) {
  for (a in c(0.01, 0.05)) {
    r <- run_farrington(a, prov = 0L)
    write_alarms(r$alarms, sprintf("farringtonFlexible_prov_d0_alpha_%s", a))
    meta$farrington[[sprintf("prov_d0_alpha_%s", a)]] <- list(secs = r$secs, n_fail = r$n_fail, range_start = r$range_start)
  }
}
if ("nomin" %in% sections) {
  for (a in c(0.01, 0.05)) {
    r <- run_farrington(a, limit54 = c(0, 4))
    write_alarms(r$alarms, sprintf("farringtonFlexible_limit54_0_4_alpha_%s", a))
    meta$farrington[[sprintf("limit54_0_4_alpha_%s", a)]] <- list(secs = r$secs, n_fail = r$n_fail, range_start = r$range_start)
  }
}

cat("\n== bodaDelay (delay=TRUE) ==\n")
if ("boda" %in% sections) {
  bd <- run_bayes_all(run_boda_delay, "bodaDelay")
  write_alarms(bd$alarms, "bodaDelay_alpha_0.05")
  meta$bodaDelay <- list(secs = bd$secs, states_ok = bd$ok, errors = bd$errors)

  cat("\n== boda (delay=FALSE) ==\n")
  bo <- run_bayes_all(run_boda_plain, "boda")
  write_alarms(bo$alarms, "boda_alpha_0.05")
  meta$boda <- list(secs = bo$secs, states_ok = bo$ok, errors = bo$errors)
}

json <- jsonlite::toJSON(meta, auto_unbox = TRUE, pretty = TRUE, null = "null")
writeLines(json, file.path(out_dir, "meta.json"))
cat("\ndone ->", out_dir, "\n")
