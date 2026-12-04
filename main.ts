// Undervisited Radar: rank the next Roblox breakout.
//
// Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
// /output/<id>.out. The snapshot holds simulated games; a game breaks out
// when it is eligible (visits < 25000) and reaches 100000 visits within the
// 30 days after the snapshot.
//
// Approach, calibrated on the 12 public practice snapshots:
//  * Per game, measure the recent level (median of the last 7 daily counts
//    and of the nonzero days), the log-linear growth slope over the nonzero
//    days only (leading zeros are launch days, not growth), how the slope
//    changed from the first nonzero days to the last ones, whether the last
//    day is still near the 14-day maximum (a spike that already faded is a
//    bad sign), and staying power (favorites share and session length).
//    New launches (few nonzero days) are scored with the same features but
//    their slope is shrunk by sqrt(n_nonzero / 14), because a slope from
//    two days is mostly noise.
//  * Two linear models fitted on the practice snapshots score each game:
//    a ridge model predicts log10(future visits) and, minus log10(needed
//    visits), ranks the games; a logistic model gives a breakout
//    probability used as a confidence gate.
//  * The whole platform's drift is measured too (median slope of the
//    established games, median slope of the eligible games, slope of the
//    established games' summed daily visits). On a week where all three
//    point down the answer is an empty list: a nothing-broke-out week
//    scores 1 only for the empty list and 0 for any pick. Otherwise the
//    list length follows the expected breakout count for the week kind:
//    3 on a quiet week, 6 on a normal week, 10 on a viral week.
//    Listing more picks than there are breakouts only dilutes the score,
//    so short lists on quiet weeks matter as much as good ranking.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function log10(x: number): number {
  return Math.log(x) / Math.LN10;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  let t = 0;
  for (const x of xs) t += x;
  return t / xs.length;
}

// Log-linear slope of log(x + 1) against the day index, over the given
// (index, value) pairs.
function slopeAt(days: number[], vals: number[]): number {
  const n = days.length;
  if (n < 2) return 0;
  const ys = vals.map((v) => Math.log(v + 1));
  const mx = mean(days);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (days[i] - mx) * (ys[i] - my);
    den += (days[i] - mx) * (days[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function slopeSeries(d: number[]): number {
  const days: number[] = [];
  for (let i = 0; i < d.length; i++) days.push(i);
  return slopeAt(days, d);
}

// Feature vector, in the exact order the fitted weights expect:
// 0 const, 1 log10(median nonzero + 1), 2 log10(median last7 + 1),
// 3 slope over nonzero days (shrunk), 4 slope over last 5 nonzero days
// (shrunk), 5 log10(last7 mean / first7 mean), 6 log10(late/early
// nonzero mean), 7 favorites share x10, 8 log(session),
// 9 log10(age), 10 log10(visits + 1), 11 log10(spike ratio),
// 12 last day / max day, 13 share of last7 days above first7 mean,
// 14 share of up days, 15 new launch (fewer than 10 nonzero days),
// 16 new x favorites, 17 new x log(session), 18 slope x favorites,
// 19 slope x log(session), 20 platform slope x10, 21 log10(need + 1),
// 22 -days since max / 13, 23 deceleration (late slope - early slope),
// 24 late slope (shrunk), 25 log10(last3 mean / previous-4 mean),
// 26 growth consistency, 27 slope squared x5, 28 favorites x log(session),
// 29 log10(median nonzero + 1) x slope, 30 platform slope x10 x slope,
// 31 (favorites x10) squared / 10.
function features(
  g: Game,
  plat: number,
): { vec: number[]; need: number } {
  const d = g.daily_visits;
  const n = d.length;
  const nz = d.filter((x) => x > 0);
  const nzn = nz.length;
  const idx: number[] = [];
  for (let j = 0; j < n; j++) if (d[j] > 0) idx.push(j);
  const snz = slopeAt(idx, idx.map((j) => d[j]));
  const last5Idx = idx.slice(-5);
  const s5nz = slopeAt(last5Idx, last5Idx.map((j) => d[j]));
  const first5Idx = idx.slice(0, 5);
  const sEarly = slopeAt(first5Idx, first5Idx.map((j) => d[j]));
  const sLate = slopeAt(last5Idx, last5Idx.map((j) => d[j]));
  const shr = Math.sqrt(Math.min(nzn, 14) / 14);
  const k = Math.min(7, n);
  const last7 = d.slice(n - k);
  const first7 = d.slice(0, k);
  const med7 = median(last7);
  const mednz = median(nz);
  const mx = Math.max(...d, 0);
  const maxDay = d.indexOf(mx);
  const last3 = d.slice(Math.max(0, n - 3));
  const prev4 = d.slice(Math.max(0, n - 7), Math.max(0, n - 3));
  const lateEarly =
    nz.length >= 3
      ? mean(nz.slice(-3)) / (mean(nz.slice(0, 3)) + 1)
      : 1;
  const ratio77 = mean(last7) / (mean(first7) + 1);
  const firstMean = mean(first7);
  const cons =
    last7.length === 0
      ? 0
      : last7.filter((x) => x > firstMean).length / last7.length;
  let up = 0;
  for (let j = 1; j < n; j++) if (d[j] > d[j - 1]) up++;
  const updays = n > 1 ? up / (n - 1) : 0;
  let growCons = 0;
  for (let j = 1; j < n; j++) if (d[j] >= d[j - 1] && d[j] > 0) growCons++;
  growCons = n > 1 ? growCons / (n - 1) : 0;
  const fav = g.favorites / Math.max(1, g.visits);
  const sess = Math.max(0.1, g.avg_session_min);
  const logSess = Math.log(sess);
  const isNew = nzn < 10 ? 1 : 0;
  const need = 100000 - g.visits;
  const logMedNz = log10(mednz + 1);
  const vec: number[] = [
    1,
    logMedNz,
    log10(med7 + 1),
    snz * shr,
    s5nz * shr,
    log10(ratio77),
    log10(lateEarly),
    fav * 10,
    logSess,
    log10(Math.max(1, g.days_since_release)),
    log10(g.visits + 1),
    log10(mx / (mednz + 1)),
    d[n - 1] / (mx + 1),
    cons,
    updays,
    isNew,
    isNew * fav * 10,
    isNew * logSess,
    snz * fav * 10,
    snz * logSess,
    plat * 10,
    log10(need + 1),
    -(n - 1 - maxDay) / 13,
    sLate - sEarly,
    sLate * shr,
    log10(mean(last3) / (mean(prev4) + 1)),
    growCons,
    snz * snz * 5,
    fav * 10 * logSess,
    logMedNz * snz,
    plat * 10 * snz,
    (fav * 10 * fav * 10) / 10,
  ];
  return { vec, need };
}

// Standardisation (mean / sd) of the feature vector on the 12 practice
// snapshots, shared by both models.
const FEAT_MU = [
  0, 1.987413, 1.773859, 0.015873, 0.0122, 0.455824, 0.070387, 0.524672,
  2.459892, 1.551636, 3.50054, 0.280636, 0.662628, 0.52129, 0.409529,
  0.192688, 0.103653, 0.467183, 0.009578, 0.043582, 0.080358, 4.971366,
  -0.420215, 0.009805, 0.0122, 0.254549, 0.454789, 0.051453, 1.406503,
  0.027491, 0.005979, 0.036437,
];
const FEAT_SD = [
  1, 0.638019, 0.836841, 0.077809, 0.182243, 0.844708, 0.360522, 0.29847,
  0.620091, 0.686942, 0.571093, 0.35235, 0.265569, 0.355916, 0.173186,
  0.39441, 0.253984, 0.996075, 0.059342, 0.255841, 0.186426, 0.031042,
  0.362476, 0.184072, 0.182243, 0.75293, 0.190892, 0.136169, 1.001449,
  0.234103, 0.021636, 0.043241,
];

// Ridge weights: predict log10(future visits in the next 30 days).
const RIDGE_W = [
  3.463571, 0.559203, 0.070779, 0.105486, -0.020411, -0.083979, 0.188787,
  0.042382, 0.027035, -0.066629, 0.00012, -0.081192, 0.099948, -0.038998,
  0.059572, -0.041127, 0.025114, 0.039513, 0.036676, 0.031192, 0.031094,
  0.000985, 0.01802, -0.030887, -0.020411, 0.050937, -0.014671, -0.008134,
  -0.010569, -0.046699, 0.055358, -0.018384,
];

// Logistic weights: predict P(breakout), used only as a confidence gate.
const LOGIT_W = [
  -4.852383, 0.642227, 0.288177, 0.314216, -0.084366, 0.016524, 0.490612,
  0.251827, 0.263211, -0.309816, 0.260785, -0.334616, 0.415329, -0.215447,
  0.19186, -0.055041, 0.056493, 0.031453, -0.007997, 0.022875, 0.311278,
  0.025178, 0.078969, -0.114267, -0.084366, 0.241551, 0.117377, -0.076555,
  0.165741, 0.23954, 0.157484, -0.066545,
];

function dot(w: number[], vec: number[]): number {
  let s = 0;
  for (let i = 0; i < w.length; i++) {
    const z = (vec[i] - FEAT_MU[i]) / FEAT_SD[i];
    s += w[i] * z;
  }
  return s;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const names = readdirSync(inputDir).filter((f) => f.endsWith(".in"));
  if (names.length === 0) {
    mkdirSync(outputDir, { recursive: true });
    writeFileSync(join(outputDir, "answer.out"), JSON.stringify({ ranked: [] }));
    return;
  }
  names.sort();
  const inName = names[0];
  const id = inName.slice(0, -3);
  const snap = JSON.parse(readFileSync(join(inputDir, inName), "utf8")) as {
    games: Game[];
  };
  const games = snap.games ?? [];

  // Platform drift from the established games (visits >= 25000): their
  // median per-game slope and the slope of their summed daily visits.
  const established = games.filter((g) => g.visits >= 25000);
  const plat = established.length
    ? slopeSeries(
        established[0].daily_visits.map((_, j) =>
          established.reduce((t, g) => t + (g.daily_visits[j] ?? 0), 0),
        ),
      )
    : 0;
  const medEst = established.length
    ? median(established.map((g) => slopeSeries(g.daily_visits)))
    : 0;

  const scored: { id: string; rank: number; p: number }[] = [];
  const snzs: number[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const { vec, need } = features(g, plat);
    snzs.push(vec[3]);
    const rank = dot(RIDGE_W, vec) - log10(need + 1);
    const z = dot(LOGIT_W, vec);
    const p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
    scored.push({ id: g.id, rank, p });
  }

  // Week kind: on the practice snapshots this index was about -0.05 on
  // nothing-broke-out weeks and -0.014 to +0.10 on weeks with breakouts.
  const weekIdx = medEst + median(snzs) + plat;
  let ranked: string[] = [];
  if (weekIdx >= -0.03 && scored.length > 0) {
    const limit = weekIdx < 0.01 ? 3 : weekIdx < 0.04 ? 6 : 10;
    scored.sort((a, b) => b.rank - a.rank || (a.id < b.id ? -1 : 1));
    ranked = scored
      .filter((s) => s.p >= 0.08)
      .slice(0, limit)
      .map((s) => s.id);
  }

  mkdirSync(outputDir, { recursive: true });
  writeFileSync(
    join(outputDir, `${id}.out`),
    JSON.stringify({ ranked }) + "\n",
  );
}

main();
