// Undervisited Radar: rank the next Roblox breakout.
//
// Reads one snapshot of Roblox game records from /input/<id>.in and writes a
// ranked shortlist of game ids to /output/<id>.out. Only games under 25,000
// total visits may be picked; the list holds at most 10 ids, likeliest first.
// An empty list is a valid answer (it is the right answer on a week where
// nothing breaks out).
//
// How it decides:
//  * Each eligible game gets a set of features from its 14 daily visit counts
//    (recent level, log-linear growth slope over the days it was live, how the
//    slope changes from the first half to the second, whether the last day is
//    still at the peak, favourites share and session length for staying power).
//  * A ridge model fitted on the 12 public practice snapshots predicts the
//    log of the game's visits over the next 30 days. The ranking score is
//    that prediction minus the log of the visits still needed to reach
//    100,000, so a game ranks high when its predicted growth covers its gap.
//  * A small logistic model turns the ranking score plus a few staying-power
//    signals into a breakout probability; games below 0.12 are not picked.
//  * The whole platform's drift (median slope of the big established games,
//    median slope of the eligible games, slope of the established games'
//    summed daily visits) tells the kind of week. When the drift is clearly
//    negative nothing breaks out, so the answer is the empty list. Otherwise
//    the list is 3 picks on a quiet week, 6 on a normal week, 10 on a viral
//    week, because listing more picks than there are breakouts only dilutes
//    the score.
// The program is deterministic: no randomness, no clock, no network, and the
// same input always produces the same bytes.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from "node:fs";
import { join } from "node:path";

// --- fitted model ---------------------------------------------------------
// Weights fitted on the 12 public practice snapshots (ridge, lambda 3, and a
// logistic gate). The feature order below must match RIDGE_MU / RIDGE_SD.
const RIDGE_MU: number[] = [
  3.500167, 1.773859, 1.987413, 2.053134, 2.277222, 0.006942, 0.006894,
  0.003482, 0.005333, 0.006641, 0.677333, 1.756193, 0.052467, 13.89871,
  1.551636, 0.852258, 0.502229, 1.984049, 3.50278, 4.971361, -3.197502,
  0.009676, 2.068387, -0.503363, 0.074497, 0.561698,
];
const RIDGE_SD: number[] = [
  0.571671, 0.836841, 0.638019, 0.68228, 0.728645, 0.043506, 0.033792,
  0.080404, 0.06987, 0.065582, 0.269529, 3.682061, 0.029847, 7.748136,
  0.686942, 0.287697, 0.200347, 0.7223, 6.574814, 0.031042, 0.853266,
  0.507061, 4.02776, 0.737639, 0.31875, 1.108455,
];
// Intercept first, then one weight per feature in the order of gameFeatures.
const RIDGE_W: number[] = [
  3.473986, 0.023893, -0.00794, 0.702704, 0.068678, -0.015916, -0.200043,
  0.505687, -0.025243, 0.022767, -0.019833, 0.059747, 0.05911, 0.026643,
  0.028226, -0.080024, 0.006269, 0.029284, -0.15005, -0.134371, 0.000095,
  -0.00779, 0.057038, -0.006269, 0.006715, -0.016819, -0.060764,
];
// Logistic gate inputs, in order: ranking score, shrunk slope, last/max,
// favourites share, session length, log of the last day.
const LOGIT_MU: number[] = [-1.497375, 0.006894, 0.677333, 0.052467, 13.89871, 2.053134];
const LOGIT_SD: number[] = [0.710037, 0.033792, 0.269529, 0.029847, 7.748136, 0.68228];
const LOGIT_W: number[] = [-3.89211, 0.728092, 0.453101, 0.332904, 0.242273, 0.113792, 0.142591];

const GATE = 0.12;
const NOTHING_THRESH = -0.015;
const VIRAL_THRESH = 0.025;
const NORMAL_THRESH = -0.002;

// --- small numeric helpers ------------------------------------------------
function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

function log10(x: number): number {
  return Math.log10(Math.max(x, 1e-9));
}

// Least-squares slope of log10(count + 1) against day number.
function logSlope(days: number[], counts: number[]): number {
  const n = days.length;
  if (n < 2) return 0;
  const mx = mean(days);
  const my = mean(counts);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (days[i] - mx) * (counts[i] - my);
    den += (days[i] - mx) * (days[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function sigmoid(z: number): number {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

// --- per-game features ----------------------------------------------------
// Returns the 26 features in the order RIDGE_MU / RIDGE_SD expect.
function gameFeatures(g: any): number[] {
  const d: number[] = g.daily_visits;
  const n = d.length;
  const liveDays: number[] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) liveDays.push(i);
  const live = liveDays.map((i) => d[i]);
  const nLive = live.length;
  const last7 = d.slice(-7);
  const last3 = d.slice(-3);
  const first3 = live.slice(0, 3);
  const peak = Math.max(...d, 0);
  const medLive = median(live);
  const med7 = median(last7);
  const slopeAll = logSlope(liveDays, liveDays.map((i) => log10(d[i] + 1)));
  const half = Math.max(1, Math.floor(liveDays.length / 2));
  const early = liveDays.slice(0, half);
  const late = liveDays.slice(half);
  const slopeEarly = logSlope(early, early.map((i) => log10(d[i] + 1)));
  const slopeLate = logSlope(late, late.map((i) => log10(d[i] + 1)));
  // Slope over the last seven days only (recent trajectory).
  const recentDays: number[] = [];
  for (let i = 7; i < 14; i++) if (i < n && d[i] > 0) recentDays.push(i);
  const slope7 = logSlope(recentDays, recentDays.map((i) => log10(d[i] + 1)));
  // Share of live day-to-day steps that did not fall.
  let up = 0;
  let steps = 0;
  for (let k = 1; k < liveDays.length; k++) {
    if (liveDays[k] === liveDays[k - 1] + 1) {
      steps++;
      if (d[liveDays[k]] >= d[liveDays[k - 1]]) up++;
    }
  }
  const shrink = Math.sqrt(nLive / 14);
  const sumLast3 = last3.reduce((a, b) => a + b, 0);
  const sumPrev3 = d.slice(4, 7).reduce((a, b) => a + b, 0);
  const need = Math.max(100000 - g.visits, 1);
  return [
    log10(g.visits),
    log10(med7 + 1),
    log10(medLive + 1),
    log10(d[n - 1] + 1),
    log10(peak + 1),
    slopeAll,
    slopeAll * shrink,
    slopeLate - slopeEarly,
    slopeLate,
    slope7,
    peak > 0 ? d[n - 1] / peak : 0,
    medLive > 0 ? d[n - 1] / medLive : 0,
    g.favorites / Math.max(g.visits, 1),
    g.avg_session_min,
    log10(g.days_since_release),
    nLive / 14,
    steps > 0 ? up / steps : 0,
    log10(median(last3) + 1),
    peak > 0 ? peak / Math.max(medLive, 1) : 0,
    log10(need),
    log10(med7 + 1) - log10(need),
    log10(median(last3) + 1) - log10(median(first3) + 1),
    liveDays.length > 0 ? liveDays[0] : 14,
    log10(med7 + 1) - log10(peak + 1),
    logSlope([0, 1, 2], last3.map((v) => log10(v + 1))),
    log10(sumLast3 + 1) - log10(sumPrev3 + 1),
  ];
}

// --- platform drift (kind of week) ----------------------------------------
// Median growth slope of the big established games, of the eligible games,
// and of the established games' summed daily visits, added together.
// On the public practice weeks this sits near -0.023 on weeks where nothing
// broke out, near -0.007 to 0.003 on quiet weeks, near 0 to 0.009 on normal
// weeks and above 0.03 on viral weeks.
function weekDrift(games: any[]): number {
  const big = games.filter((g) => g.visits >= 25000);
  const small = games.filter((g) => g.visits < 25000);
  const slopeOf = (g: any): number => {
    const days: number[] = [];
    const vals: number[] = [];
    g.daily_visits.forEach((v: number, i: number) => {
      if (v > 0) {
        days.push(i);
        vals.push(log10(v + 1));
      }
    });
    return logSlope(days, vals);
  };
  const bigSlope = median(big.map(slopeOf));
  const smallSlope = median(small.map(slopeOf));
  // Sum the big games' daily visits over the days the snapshot actually has
  // (the brief's example carries 7 days, hidden and practice ones 14).
  // Padding the sum with zeros past the last day would fake a cliff.
  const ndays = games.length > 0 ? games[0].daily_visits.length : 14;
  const summed = new Array(ndays).fill(0);
  for (const g of big) {
    g.daily_visits.forEach((v: number, i: number) => {
      if (i < ndays) summed[i] += v;
    });
  }
  const days = [...Array(ndays).keys()];
  const platSlope = logSlope(days, summed.map((v) => log10(v + 1)));
  return bigSlope + smallSlope + platSlope;
}

// --- scoring ---------------------------------------------------------------
function rankGames(games: any[]): string[] {
  const eligible = games.filter((g) => g.visits < 25000);
  const drift = weekDrift(games);
  if (drift < NOTHING_THRESH) return [];
  const kind = drift > VIRAL_THRESH ? "viral" : drift > NORMAL_THRESH ? "normal" : "quiet";
  const limit = kind === "viral" ? 10 : kind === "normal" ? 6 : 3;

  const scored = eligible.map((g) => {
    const f = gameFeatures(g);
    let pred = RIDGE_W[0];
    for (let j = 0; j < f.length; j++) {
      pred += RIDGE_W[j + 1] * ((f[j] - RIDGE_MU[j]) / RIDGE_SD[j]);
    }
    const rankScore = pred - f[19]; // predicted log future minus log needed
    const gateIn = [rankScore, f[6], f[10], f[12], f[13], f[3]];
    let z = LOGIT_W[0];
    for (let j = 0; j < gateIn.length; j++) {
      z += LOGIT_W[j + 1] * ((gateIn[j] - LOGIT_MU[j]) / LOGIT_SD[j]);
    }
    return { id: g.id, rankScore, p: sigmoid(z) };
  });

  scored.sort((a, b) => {
    if (b.rankScore !== a.rankScore) return b.rankScore - a.rankScore;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  const picks: string[] = [];
  for (const s of scored) {
    if (picks.length >= limit) break;
    if (s.p < GATE) continue;
    picks.push(s.id);
  }
  return picks;
}

// --- entry point -----------------------------------------------------------
// The grader mounts one case at /input/<id>.in and reads /output/<id>.out.
// The case id comes from argv, or from the one .in file in /input.
// For local testing, INPUT_FILE / OUTPUT_FILE override the paths.
function main(): void {
  const argvId = process.argv[2];
  let inputPath = process.env.INPUT_FILE || "";
  let outputPath = process.env.OUTPUT_FILE || "";
  let caseId = "";
  if (!inputPath) {
    if (argvId && argvId.endsWith(".in")) {
      inputPath = argvId;
      caseId = argvId.split("/").pop()!.replace(/\.in$/, "");
    } else if (argvId) {
      caseId = argvId;
      inputPath = join("/input", caseId + ".in");
    } else {
      const files = readdirSync("/input").filter((f) => f.endsWith(".in"));
      if (files.length === 0) throw new Error("no .in file found in /input");
      caseId = files[0].replace(/\.in$/, "");
      inputPath = join("/input", files[0]);
    }
  } else {
    caseId = inputPath.split("/").pop()!.replace(/\.in$/, "");
  }
  if (!outputPath) outputPath = join("/output", caseId + ".out");

  const snap = JSON.parse(readFileSync(inputPath, "utf8"));
  const picks = rankGames(snap.games);
  mkdirSync("/output", { recursive: true });
  writeFileSync(outputPath, JSON.stringify({ ranked: picks }) + "\n", "utf8");
}

main();
