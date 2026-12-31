# Independent re-check in base R. Uses only the cleaned price table: its own calendar, volatility,
# option formulas, hedging loop, and pull-back ratio. Nothing is shared with the Python code.
args <- commandArgs(trailingOnly = TRUE)
p <- read.csv(args[1], stringsAsFactors = FALSE)
p$date <- as.Date(p$date)
ship <- 1.20; fee <- 0.025

# ---- wide tables: rows are days, columns are delivery months ----
wide <- function(v) { x <- p[!is.na(p[[v]]), ]; tapply(x[[v]], list(as.character(x$date), x$delivery), mean) }
J <- wide("jkm"); K <- wide("ttf")
keep <- intersect(rownames(J), rownames(K)); J <- J[keep, ]; K <- K[keep, ]; days <- as.Date(keep)

# ---- calendar ----
easter <- function(y) { a <- y %% 19; b <- y %/% 100; c <- y %% 100; d <- (19*a + b - b%/%4 - ((b - (b+8)%/%25 + 1)%/%3) + 15) %% 30
  e <- (32 + 2*(b%%4) + 2*(c%/%4) - d - c%%4) %% 7; f <- d + e - 7*((a + 11*d + 22*e)%/%451) + 114
  as.Date(sprintf("%d-%02d-%02d", y, f %/% 31, f %% 31 + 1)) }
hol <- do.call(c, lapply(2015:2028, function(y) c(as.Date(paste0(y, c("-01-01", "-12-25", "-12-26"))), easter(y) - 2, easter(y) + 1)))
open_day <- function(d) !(format(d, "%u") %in% c("6", "7")) & !(d %in% hol)
back <- function(d) { while (!open_day(d)) d <- d - 1; d }
addm <- function(ym, k) { n <- as.integer(substr(ym, 1, 4))*12 + as.integer(substr(ym, 6, 7)) - 1 + k; sprintf("%d-%02d", n %/% 12, n %% 12 + 1) }
last_price_day <- function(d) max(days[days <= d])
minus3 <- function(d) { m <- addm(format(d, "%Y-%m"), -3); last <- as.integer(format(as.Date(paste0(addm(m, 1), "-01")) - 1, "%d"))
  as.Date(sprintf("%s-%02d", m, min(as.integer(format(d, "%d")), last))) }

# ---- volatility: weekly moves of the pair whose Europe month is three ahead, past 252 days ----
n <- length(days); g <- lj <- lk <- rep(NA_real_, n)
for (i in 6:n) { e <- addm(format(days[i], "%Y-%m"), 3); a <- addm(e, 1)
  if (!(a %in% colnames(J)) || !(e %in% colnames(K))) next
  j1 <- J[i, a]; j0 <- J[i-5, a]; k1 <- K[i, e]; k0 <- K[i-5, e]
  g[i] <- (j1 - k1) - (j0 - k0); lj[i] <- log(j1/j0); lk[i] <- log(k1/k0) }
yr <- sqrt(252/5)
sdw <- function(x, i) { w <- x[max(1, i-251):i]; w <- w[!is.na(w)]; sd(w) * yr }
pair <- which(!is.na(lj) & !is.na(lk))
corw <- function(i) { w <- tail(pair[pair <= i], 252); cor(lj[w], lk[w]) }

share <- function(kind, i, j, k, yrs) {
  if (kind == "lock") return(rep(as.numeric(j - k > ship), 2))
  if (kind == "gap") return(rep(pnorm((j - k - ship) / (sdw(g, i) * sqrt(yrs))), 2))
  w <- k / (k + ship); a <- sdw(lj, i); b <- sdw(lk, i)
  v <- sqrt((a^2 + (w*b)^2 - 2*corw(i)*a*w*b) * yrs); d <- (log(j/(k + ship)) + v^2/2) / v
  c(pnorm(d), pnorm(d - v)) }

# ---- one cargo at a time ----
rows <- list(); whole <- small <- 0
for (m in 0:93) {
  E <- addm("2019-04", m); A <- addm(E, 1)
  D <- back(as.Date(paste0(addm(E, -1), "-15"))); S <- back(minus3(D))
  D <- last_price_day(D); S <- last_price_day(S)
  ix <- which(days >= S & days <= D); j <- J[ix, A]; k <- K[ix, E]; ok <- !is.na(j) & !is.na(k); ix <- ix[ok]; j <- j[ok]; k <- k[ok]; L <- length(ix)
  base <- max(j[L] - k[L] - ship, 0) - max(j[1] - k[1] - ship, 0)
  one <- function(kind, step, lag, start = 0) { a <- b <- 0; pnl <- 0
    for (q in 1:(L-1)) { s <- q - lag
      if (s == 1 || (s > 1 && step > 0 && (s-1) %% step == start)) {
        x <- share(kind, ix[s], j[s], k[s], max(as.numeric(D - days[ix[s]]), 1)/365)
        pnl <- pnl - fee*(abs(x[1]-a) + abs(x[2]-b)); a <- x[1]; b <- x[2] }
      pnl <- pnl - a*(j[q+1]-j[q]) + b*(k[q+1]-k[q]) }
    base + pnl - fee*(abs(a) + abs(b)) }
  # weekly: a fifth of the cargo on each of the five weekly schedules; "one_day" keeps the whole cargo on the first
  weekly <- function(kind, lag) mean(sapply(0:4, function(s) one(kind, 5, lag, s)))
  rows[[m+1]] <- data.frame(cargo = E, none = base, lock = one("lock", 0, 0), gap_once = one("gap", 0, 0), gap_weekly = weekly("gap", 0), gap_one_day = one("gap", 5, 0),
    two_once = one("two", 0, 0), two_weekly = weekly("two", 0), two_one_day = one("two", 5, 0), gap_once_next = one("gap", 0, 1), gap_weekly_next = weekly("gap", 1), two_weekly_next = weekly("two", 1),
    gap_one_day_next = one("gap", 5, 1), two_one_day_next = one("two", 5, 1), lock_next = one("lock", 0, 1))
  # rolling intrinsic: all of the cargo to Asia or back once the gap passes shipping by the fee for both legs in and out
  roll <- function(start) { a <- 0; pnl <- 0
    for (q in 1:(L-1)) { s <- q - 1
      if (s == 1 || (s > 1 && (s-1) %% 5 == start)) { h <- j[s] - k[s] - ship; x <- if (h > 4*fee) 1 else if (h < -4*fee) 0 else a; pnl <- pnl - 2*fee*abs(x - a); a <- x }
      pnl <- pnl - a*(j[q+1]-j[q]) + a*(k[q+1]-k[q]) }
    base + pnl - 2*fee*a }
  rows[[m+1]]$rolling_next <- mean(sapply(0:4, roll))
  z <- unname(j - k); whole <- whole + (z[L] - z[1])^2
  small <- small + mean(sapply(0:4, function(o) { at <- unique(c(1, seq(o + 1, L - 1, by = 5), L)); sum(diff(z[at])^2) }))
}
r <- do.call(rbind, rows)
worst5 <- function(x) mean(sort(x)[1:round(0.05*length(x))])
print(round(t(sapply(r[-1], function(x) c(average = mean(x), spread = sd(x), worst5 = worst5(x)))), 3))
cat("pull-back ratio", round(whole/small, 3), "\n")
cat("weekly minus once", round(mean(r$gap_weekly - r$gap_once), 3), " next close", round(mean(r$gap_weekly_next - r$gap_once_next), 3), "\n")
cat("the same, whole cargo on one weekday", round(mean(r$gap_one_day - r$gap_once), 3), " next close", round(mean(r$gap_one_day_next - r$gap_once_next), 3), "\n")
write.csv(r, args[2], row.names = FALSE)

# ---- second sample: Europe sold at the European LNG future, hedged with that future or with TTF, next close ----
U <- wide("eulng")
if (length(U) && ncol(U) > 0) {
  last_ttf <- function(ym) { d <- as.Date(paste0(ym, "-01")); while (!open_day(d)) d <- d + 1; for (z in 1:2) { d <- d - 1; while (!open_day(d)) d <- d - 1 }; d }
  px <- function(m, col) if (col %in% colnames(m)) m[match(as.character(days), rownames(m)), col] else rep(NA_real_, length(days))
  out <- list()
  for (m in 0:48) { E <- addm("2023-03", m); D <- last_ttf(addm(E, -1)); S <- back(minus3(D))
    if (S < as.Date("2022-12-05") || D > max(days)) next
    ix <- which(days >= S & days <= D & days != as.Date("2026-11-04")); j <- px(J, addm(E, 1))[ix]; k <- px(K, E)[ix]; u <- px(U, E)[ix]
    ok <- !is.na(j) & !is.na(k) & !is.na(u); ix <- ix[ok]; j <- j[ok]; k <- k[ok]; u <- u[ok]; L <- length(ix)
    P <- max(j[L] - u[L] - ship, 0) - max(j[1] - u[1] - ship, 0)
    run <- function(kind, leg, step, start = 0) { a <- b <- 0; pnl <- 0; keep_ship <- ship
      for (q in 1:(L-1)) { s <- q - 1
        if (s == 1 || (s > 1 && step > 0 && (s-1) %% step == start)) {
          ship <<- keep_ship + u[s] - leg[s]; x <- share(kind, ix[s], j[s], leg[s], max(as.numeric(days[ix[L]] - days[ix[s]]), 1)/365); ship <<- keep_ship
          pnl <- pnl - fee*(abs(x[1]-a) + abs(x[2]-b)); a <- x[1]; b <- x[2] }
        pnl <- pnl - a*(j[q+1]-j[q]) + b*(leg[q+1]-leg[q]) }
      P + pnl - fee*(abs(a) + abs(b)) }
    wk <- function(leg) mean(sapply(0:4, function(s) run("two", leg, 5, s)))
    wk_gap <- mean(sapply(0:4, function(z) run("gap", u, 5, z)))
    roll <- mean(sapply(0:4, function(z) { a <- 0; pnl <- 0
      for (q in 1:(L-1)) { s <- q - 1
        if (s == 1 || (s > 1 && (s-1) %% 5 == z)) { h <- j[s] - u[s] - ship; x <- if (h > 4*fee) 1 else if (h < -4*fee) 0 else a; pnl <- pnl - 2*fee*abs(x - a); a <- x }
        pnl <- pnl - a*(j[q+1]-j[q]) + a*(u[q+1]-u[q]) }
      P + pnl - 2*fee*a }))
    out[[E]] <- data.frame(cargo = E, rolling_lng = roll, gap_weekly_lng = wk_gap, none = P, lock_ttf = run("lock", k, 0), lock_lng = run("lock", u, 0), two_once_ttf = run("two", k, 0), two_once_lng = run("two", u, 0), two_weekly_ttf = wk(k), two_weekly_lng = wk(u)) }
  r2 <- do.call(rbind, out); cat("\nEuropean LNG price,", nrow(r2), "cargoes\n")
  print(round(t(sapply(r2[-1], function(x) c(average = mean(x), spread = sd(x), downside = sqrt(mean(pmin(x, 0)^2))))), 3))
  write.csv(r2, sub("\\.csv$", "_lng.csv", args[2]), row.names = FALSE)
}
