"""Summarize the circle-search experiments from saved outputs (Python 3.9+, standard library).

Run python3 summarize_results.py from the project, or import collect_results(project_path)
in a notebook. The reference detector is top_all with K=100. All methods and all tested
budgets are included in the detailed results. The output directory defaults to Results_Summary.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory
from urllib.parse import quote

REFERENCE = ("top_all", 100)
# Refined studies used in the submitted presentation, fixed for reproducibility.
PRESENTATION_STUDIES = {150: 2000000, 300: 2000000, 500: 4000000, 1000: 4000000}
TARGETS = (0.50, 0.80, 0.90, 0.95)
EXPORTS = ("runs.csv", "thresholds.csv", "summary.csv", "recommended_k.csv", "physical_summary.csv")
METRICS = {
    "true_positive": "detected",
    "correct_detection": "correct_detection",
    "geometric_recovery": "recovered",
    "eligible_center_inclusion": "eligible_hit",
    "shortlist_center_inclusion": "shortlist_hit",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def proportion(hits, n):
    """Count and pointwise 95% binomial score interval, conditional on the calibration."""
    require(n > 0 and 0 <= hits <= n, f"Invalid binomial count {hits}/{n}")
    z = NormalDist().inv_cdf(.975)
    p = hits / n
    mid = (hits + z*z/2) / (n + z*z)
    half = z * math.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return dict(count=hits, n=n, rate=p, low95=max(0., mid-half), high95=min(1., mid+half))


def named(prefix, values):
    return {f"{prefix}_{key}": value for key, value in values.items()}


@lru_cache(maxsize=None)
def cutoff_ranks(m, alpha):
    """Ascending order-statistic ranks for a pointwise interval on the population cutoff."""
    q = 1-alpha
    cumulative = 0.
    low = None
    for k in range(m+1):
        log_mass = (math.lgamma(m+1) - math.lgamma(k+1) - math.lgamma(m-k+1)
                    + k*math.log(q) + (m-k)*math.log1p(-q))
        cumulative += math.exp(log_mass)
        if low is None and cumulative >= .025:
            low = k
        if cumulative >= .975:
            return low, k+1
    raise ValueError("Could not determine calibration order statistics")


def configuration(row):
    return int(row["total"]), row["method"], int(row["K"])


def calibrations(folder, settings, designs):
    """Reconstruct strict thresholds from background fields. Read the archive in one pass."""
    totals = settings["totals"]
    alpha = settings["alpha"]
    require(0 < alpha < 1, "Invalid global significance level")
    expected_m = settings["n_calibration"]
    null = defaultdict(dict)
    with (folder/"runs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["phase"] == "calibration":
                scores = null[configuration(row)]
                seed = int(row["seed"])
                require(seed not in scores, f"Repeated calibration seed {seed} in {folder.name}")
                score = float(row["score"])
                require(math.isfinite(score) and score >= 0, "Invalid saved search score")
                scores[seed] = score
    expected = {(n, method, k) for n in totals for method, k in designs}
    require(null.keys() == expected, "Calibration grid differs from settings")
    first_method, first_k = designs[0]
    for n in totals:
        reference_seeds = null[n, first_method, first_k].keys()
        require(all(null[n, m, k].keys() == reference_seeds for m, k in designs),
                f"Calibration skies differ across searches at N={n}")
    cutoffs = {}
    for row in read_csv(folder/"thresholds.csv"):
        key = configuration(row)
        require(key in null and key not in cutoffs, f"Unexpected or duplicate cutoff {key}")
        scores = sorted(null[key].values())
        m = len(scores)
        require(m == expected_m == int(row["M"]), f"Wrong calibration size at {key}")
        rank = math.floor(alpha*(m+1) + 1e-12)
        cut = scores[-rank] if rank else math.inf
        require(math.isclose(cut, float(row["score_strictly_above"]), rel_tol=1e-12),
                f"Saved and reconstructed cutoffs disagree at {key}")
        low, high = cutoff_ranks(m, alpha)
        score_low = scores[low-1] if low else 0.
        score_high = scores[high-1] if high <= m else math.inf
        radial = key[1] != "peaks_angular"
        local_p = math.exp(-cut) if radial else None
        saved_p = float(row["local_p_strictly_below"] or "nan")
        require(math.isclose(local_p, saved_p, rel_tol=1e-12) if radial else math.isnan(saved_p),
                f"Unexpected local p-value boundary at {key}")
        cutoffs[key] = dict(global_alpha=alpha, calibration_n=m, global_p_resolution=1/(m+1),
                            score_strictly_above=cut, score_low95=score_low, score_high95=score_high,
                            local_p_strictly_below=local_p, local_p_low95=math.exp(-score_high) if radial else None,
                            local_p_high95=math.exp(-score_low) if radial else None)
    require(cutoffs.keys() == expected, "Missing archived cutoffs")
    return cutoffs


def check_trial_counts(folder, cells, cutoffs):
    """Recount outcomes by unique sky and check the matched decision against the saved score."""
    seeds = defaultdict(set)
    totals = defaultdict(Counter)
    with (folder/"runs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            phase = row["phase"]
            if phase not in ("validation", "development", "test"):
                continue
            n, method, k = configuration(row)
            key = phase, n, int(row["signal_injected"]), method, k
            seed = int(row["seed"])
            require(key in cells and seed not in seeds[key], f"Unexpected or repeated trial {key}, seed {seed}")
            seeds[key].add(seed)
            cutoff = cutoffs[n,method,k]
            require(row["has_candidate"] in ("True","False"), f"Invalid candidate flag for {key}")
            detected = row["has_candidate"] == "True" and float(row["score"]) > cutoff["score_strictly_above"]
            require(str(detected) == row["detected"], f"Saved detection disagrees with calibration at {key}")
            metrics = ("detected",) if phase == "validation" else METRICS.values()
            for metric in metrics:
                require(row[metric] in ("True", "False"), f"Invalid {metric} for {key}")
                totals[key][metric] += int(row[metric] == "True")
            if phase != "validation":
                require((detected and row["recovered"]=="True") == (row["correct_detection"]=="True"),
                        f"Incorrect combined success flag at {key}")
    paired_seeds = {}
    for key, row in cells.items():
        require(len(seeds[key]) == int(row["n"]), f"Missing independent trials for {key}")
        same_skies = paired_seeds.setdefault(key[:3], seeds[key])
        require(seeds[key] == same_skies, f"Searches used different skies in {key[:3]}")
        for metric, hits in totals[key].items():
            require(hits == int(row[metric+"_count"]), f"Summary disagrees with runs for {key}, {metric}")


def analysis_for_study(folder, manifest):
    settings = manifest["experiment_settings"]
    simulation = manifest["simulation_settings"]
    budgets = sorted(simulation["candidate_counts"])
    methods = settings["methods"]
    designs = [(m, k) for m in methods for k in budgets] + [("peaks_angular", simulation["angular_k"])]
    cutoffs = calibrations(folder, settings, designs)
    cells = {}
    for row in read_csv(folder/"summary.csv"):
        n, method, k = configuration(row)
        phase, s = row["phase"], int(row["signal_injected"])
        key = phase, n, s, method, k
        require(row["condition"] == "baseline" and key not in cells, f"Unexpected or duplicate summary {key}")
        require(int(row["n"]) == settings["n_"+phase], f"Incomplete sample at {key}")
        cells[key] = row
    expected = {(phase,n,s,m,k) for n in settings["totals"] for m,k in designs
                for phase in ("development","test","validation")
                for s in ([0] if phase=="validation" else settings["signals"])}
    require(cells.keys() == expected, "Final summary is missing conditions or includes unexpected cells")
    check_trial_counts(folder, cells, cutoffs)
    physical = read_csv(folder/"physical_summary.csv")
    require(len({r["condition"] for r in physical}) == len(physical) == 12
            and all(int(r["n"]) == settings["n_physical"] for r in physical),
            "Physical phase export is incomplete")
    saved_recommendations = read_csv(folder/"recommended_k.csv")
    archived_k = {(int(r["total"]),int(r["signal"]),r["method"]):r["recommended_K"]
                  for r in saved_recommendations}
    require(len(saved_recommendations) == len(archived_k), "Duplicate minimum-K recommendations")
    require(archived_k.keys() == {(n,s,m) for n in settings["totals"] for s in settings["signals"]
                                  for m in methods}, "Incomplete recommendation grid")

    records, decisions = [], []
    for n in settings["totals"]:
        for s in settings["signals"]:
            decisions_for_signal = {}
            for method in methods:
                recommendation = None
                for k in budgets:
                    dev = cells["development",n,s,method,k]
                    size = int(dev["n"])
                    if (int(dev["eligible_hit_count"])/size >= settings["target_inclusion"]
                            and int(dev["correct_detection_count"])/size >= settings["target_recovery"]):
                        recommendation = k
                        break
                saved = archived_k[n,s,method]
                require(recommendation == (int(saved) if saved else None),
                        f"Candidate recommendation mismatch at {(n,s,method)}")
                decisions_for_signal[method] = recommendation
                decision = dict(study=settings["seed_offset"], N=n, S=s, method=method,
                                minimum_tested_K=recommendation, target_inclusion=settings["target_inclusion"],
                                target_correct_detection=settings["target_recovery"],
                                development_n=settings["n_development"],
                                status="met both targets" if recommendation is not None else "no tested K met both targets")
                if recommendation is not None:
                    for phase in ("development","test"):
                        chosen = cells[phase,n,s,method,recommendation]
                        for name in ("eligible_center_inclusion","correct_detection"):
                            hits = int(chosen[METRICS[name]+"_count"])
                            decision.update(named(phase+"_"+name, proportion(hits, int(chosen["n"]))))
                decisions.append(decision)
            for method,k in designs:
                test = cells["test",n,s,method,k]
                val = cells["validation",n,0,method,k]
                rec = dict(study=settings["seed_offset"], source=folder.name, N=n, S=s, method=method, K=k,
                           center_tolerance_arcsec=simulation["recovery_settings"]["center_tolerance"],
                           relative_radius_tolerance=simulation["recovery_settings"]["radius_tolerance"],
                           minimum_tested_K=decisions_for_signal.get(method), **cutoffs[n,method,k])
                rec.update(named("false_positive", proportion(int(val["detected_count"]),int(val["n"]))))
                for name, metric in METRICS.items():
                    rec.update(named(name, proportion(int(test[metric+"_count"]),int(test["n"]))))
                for original, complement in (("true_positive","false_negative"), ("false_positive","true_negative")):
                    size = rec[original+"_n"]
                    rec.update(named(complement, proportion(size-rec[original+"_count"], size)))
                rec["significant_wrong_circle_count"] = rec["true_positive_count"] - rec["correct_detection_count"]
                for error in ("center_error","relative_radius_error","radius_bias","flash_epoch_error_days"):
                    for stat in ("n","mean","median","rmse"):
                        rec[f"{error}_{stat}"] = test.get(f"{error}_{stat}", "")
                records.append(rec)
    return records, decisions


def sensitivity_limits(records):
    counts = defaultdict(Counter)
    for row in records:
        if (row["method"],row["K"]) == REFERENCE:
            counts[row["N"]][row["S"],"hits"] += row["correct_detection_count"]
            counts[row["N"]][row["S"],"n"] += row["correct_detection_n"]
    limits = []
    for n, group in sorted(counts.items()):
        signals = sorted({s for s,metric in group})
        for target in TARGETS:
            result = dict(N=n, method=REFERENCE[0], K=REFERENCE[1], target=target, first_tested_S=None)
            for s in signals:
                rate = proportion(group[s,"hits"],group[s,"n"])
                if rate["rate"] >= target:
                    result.update(first_tested_S=s, **rate)
                    break
            limits.append(result)
    return limits


def presentation_sensitivity(records):
    """Reproduce the sensitivity curves and crossings used in the presentation."""
    selected = [r for r in records
                if (r["method"], r["K"]) == REFERENCE
                and PRESENTATION_STUDIES.get(r["N"]) == r["study"]]
    points = []
    for row in sorted(selected, key=lambda r: (r["N"], r["S"])):
        point = {key: row[key] for key in ("study", "source", "N", "S", "method", "K")}
        point.update(proportion(row["correct_detection_count"], row["correct_detection_n"]))
        points.append(point)
    limits = []
    for row in sensitivity_limits(selected):
        n = row["N"]
        source = next(r["source"] for r in selected if r["N"] == n)
        limits.append(dict(study=PRESENTATION_STUDIES[n], source=source, **row))
    return points, limits


def collect_results(project):
    """Return result rows, minimum-K rows, sensitivity crossings, included folders and status notes."""
    project = Path(project).resolve()
    all_rows, minimum_k, folders, notes = [], [], [], []
    seen = {}
    for folder in sorted(project.glob("results_*")):
        manifest_path = folder/"checkpoint_settings.json"
        if not manifest_path.is_file():
            continue
        missing = [f for f in EXPORTS if not (folder/f).is_file()]
        if missing:
            notes.append(f"{folder.name} — incomplete exports ({', '.join(missing)}).")
            continue
        manifest = json.loads(manifest_path.read_text())
        seed = manifest["experiment_settings"]["seed_offset"]
        rows, choices = analysis_for_study(folder, manifest)
        if seed in seen:
            # Worker replicas contain the same skies. Compare all reported scientific values.
            old_manifest, old_rows, old_choices, original = seen[seed]
            original_rows = [dict(row, source=original.name) for row in rows]
            require(manifest == old_manifest and original_rows == old_rows
                    and choices == old_choices, f"Conflicting experiments share seed offset {seed}")
            notes.append(f"{folder.name} — repeat of {original.name} using the same seeds, counted once.")
            continue
        seen[seed] = manifest, rows, choices, folder
        all_rows.extend(rows)
        minimum_k.extend(choices)
        folders.append(folder)
    require(bool(folders), "No complete Monte Carlo study exports found. " + " ".join(notes))
    return all_rows, minimum_k, sensitivity_limits(all_rows), folders, notes


def display_rate(group, name):
    return (f"{group[name+'_count']}/{group[name+'_n']} ({group[name+'_rate']:.1%}, "
            f"95% CI {group[name+'_low95']:.1%}–{group[name+'_high95']:.1%})")


def show_case(records, case):
    study, n, s, method, k = case
    key = int(study), int(n), int(s), method, int(k)
    match = next((r for r in records if (r["study"],r["N"],r["S"],r["method"],r["K"]) == key), None)
    require(match is not None, f"No completed result for {key}. See detector_results.csv for available settings.")
    print(f"Study {study}, {n} total photons, {s} injected ring photons, {method}, {k} centers")
    print(f"Whole-search detection rule: global p ≤ {match['global_alpha']:g}")
    if match["local_p_strictly_below"] is None:
        print(f"Angular score must exceed {match['score_strictly_above']:.6g}.")
    else:
        print(f"Local p must be below {match['local_p_strictly_below']:.6g} "
              f"(population cutoff 95% interval {match['local_p_low95']:.3g}–{match['local_p_high95']:.3g}).")
    minimum = match["minimum_tested_K"]
    if method == "peaks_angular":
        print("Only one angular budget was tested; a minimum K cannot be estimated.")
    elif minimum is None:
        print("None of the tested center counts met both development targets.")
    else:
        print(f"Smallest tested center count meeting both development targets: {minimum}")
    for name, label in [("true_positive", "Flagged a ring on skies with an injected ring"),
                        ("false_positive", "Flagged a ring on background-only skies"),
                        ("eligible_center_inclusion", "Included a candidate near the true center"),
                        ("geometric_recovery", "Recovered the center and radius"),
                        ("correct_detection", "Flagged a ring and recovered the correct geometry")]:
        print(f"  {label}: {display_rate(match, name)}")


def overview(records, decisions, limits, folders, notes, out):
    primary = [r for r in records if (r["method"],r["K"]) == REFERENCE]
    lines = ["# Circle detection results", "",
             "N is the total photon count. S is the injected ring count. K is the maximum number of possible centers examined.",
             "", "## Reference detector", "",
             "These are separate calibrations for top_all at K = 100. A true positive is a significant result on a ring-present sky. A correct detection also recovers the injected center and radius. "
             "The false-positive rate uses independent background-only skies. Signal-present rates below combine the study’s tested signal strengths, weighted by the number of skies.",
             "", "| Seed offset | N | Global p ≤ | Local p strictly below | False alarms | True positives | Correct detections |",
             "|---:|---:|---:|---:|---|---|---|"]
    for study,n in sorted({(r["study"],r["N"]) for r in primary}):
        group = [r for r in primary if (r["study"],r["N"])==(study,n)]
        row = group[0]
        sums = []
        for name in ("true_positive","correct_detection"):
            hits = sum(r[name+"_count"] for r in group)
            size = sum(r[name+"_n"] for r in group)
            sums.append(f"{hits}/{size} ({hits/size:.1%})")
        lines.append(f"| {study} | {n} | {row['global_alpha']:g} | {row['local_p_strictly_below']:.3g} | "
                     f"{display_rate(row,'false_positive')} | {' | '.join(sums)} |")
    total = sum(r["true_positive_n"] for r in primary)
    positives = sum(r["true_positive_count"] for r in primary)
    correct = sum(r["correct_detection_count"] for r in primary)
    lines.extend(["", f"Across {total:,} independent held-out fields on these signal grids, "
                  f"{positives:,} ({positives/total:.1%}) triggered a detection and {correct:,} ({correct/total:.1%}) "
                  "gave a significant circle with the correct geometry.", "", "## How many centers were needed?", ""])
    targets = sorted({(r["target_inclusion"], r["target_correct_detection"]) for r in decisions})
    for inclusion, recovery in targets:
        relevant = [r for r in decisions if r["method"] == REFERENCE[0] and
                    (r["target_inclusion"], r["target_correct_detection"]) == (inclusion, recovery)]
        passed = sum(r["minimum_tested_K"] is not None for r in relevant)
        lines.append(f"The development rule required a candidate near the true center in at least {inclusion:.0%} "
                     f"of skies and a significant, geometrically correct ring in at least {recovery:.0%}. "
                     f"A tested K met both goals in {passed}/{len(relevant)} study and signal conditions.")
    lines.extend(["", "Each entry gives the smallest tested K meeting both development targets for top_all. "
                  "A dash means every tested K missed at least one target. Each study used independent test skies to check its selection.",
                  "", "| Seed offset | N | Injected photons S → minimum K |","|---:|---:|---|"])
    for study,n in sorted({(r["study"],r["N"]) for r in decisions}):
        group = sorted((r for r in decisions if (r["study"],r["N"],r["method"])==(study,n,REFERENCE[0])),
                       key=lambda r:r["S"])
        pairs = ", ".join(f"{r['S']} → {r['minimum_tested_K'] or '—'}" for r in group)
        lines.append(f"| {study} | {n} | {pairs} |")
    lines.extend(["", "## First tested signal count reaching each correct-detection rate (pooled studies)", "",
                  "Independent test counts are pooled only at equal N and S after each study applies its own calibration. The pooled confidence intervals are approximate because studies have separately estimated cutoffs. This is a supplementary analysis, not the presentation figure.",
                  "", "| N | 50% | 80% | 90% | 95% |","|---:|---:|---:|---:|---:|"])
    for n in sorted({r["N"] for r in limits}):
        values = [str(r["first_tested_S"] or "—") for r in limits if r["N"]==n]
        lines.append(f"| {n} | " + " | ".join(values) + " |")
    points, refined = presentation_sensitivity(records)
    lines.extend(["", "## Refined-study sensitivity (presentation)", "",
                  "The presentation uses seed offsets 2000000 (N = 150, 300) and 4000000 (N = 500, 1000), with 30 independent test fields per signal count. The first tested signal reaching a target is not an exact detection limit. The 95% binomial confidence intervals describe the uncertainty in each measured proportion, conditional on its calibrated detector.",
                  "", "| N | Seed offset | 50% | 80% | 90% | 95% |", "|---:|---:|---:|---:|---:|---:|"])
    for n in sorted({r["N"] for r in refined}):
        values = [str(r["first_tested_S"] or "—") for r in refined if r["N"] == n]
        lines.append(f"| {n} | {PRESENTATION_STUDIES[n]} | " + " | ".join(values) + " |")
    refined_example = next((r for r in points if r["N"] == 500 and r["S"] == 20), None)
    coarse_example = next((r for r in primary if r["study"] == 3000000 and r["N"] == 500 and r["S"] == 20), None)
    if refined_example and coarse_example:
        hits = refined_example["count"] + coarse_example["correct_detection_count"]
        size = refined_example["n"] + coarse_example["correct_detection_n"]
        refined_crossing = next(r["first_tested_S"] for r in refined if r["N"] == 500 and r["target"] == 0.80)
        pooled_crossing = next(r["first_tested_S"] for r in limits if r["N"] == 500 and r["target"] == 0.80)
        lines.extend(["", f"For N = 500 and S = 20, the refined study recovered {refined_example['count']}/{refined_example['n']} rings ({refined_example['rate']:.1%}). "
                      f"The coarse study recovered {coarse_example['correct_detection_count']}/{coarse_example['correct_detection_n']}. "
                      f"Together these two studies recovered {hits}/{size} ({hits/size:.1%}). "
                      f"The first tested signal reaching 80% is {refined_crossing or 'not reached'} in the refined study and {pooled_crossing or 'not reached'} in the pooled analysis. Both tables are retained."])
    missing = sorted(set(PRESENTATION_STUDIES) - {r["N"] for r in points})
    if missing:
        lines.extend(["", "Missing presentation-study totals: " + ", ".join(map(str, missing)) + ". No replacement studies are substituted."])
    lines.extend(["", "## Other saved results", ""])
    def link(file, label):
        return f"[{label}]({quote(os.path.relpath(file, out))})"
    for f in folders:
        sources = [link(f/"physical_summary.csv", "recovery by physical condition")]
        for filename, label in [("runtime.csv", "recorded search times"), ("width_comparison.csv", "annulus widths")]:
            if (f/filename).is_file():
                sources.append(link(f/filename, label))
        lines.append(f"- {f.name} — " + ", ".join(sources) + ".")
        mcmc = f/"mcmc_extended"/"mcmc_summary.csv"
        if mcmc.is_file():
            batch = read_csv(mcmc)
            sums = {k:sum(int(r[k]) for r in batch)
                    for k in ("selected","skipped","failed_diagnostics","passed_diagnostics","delay_covered")}
            lines.append(f"- Extended MCMC selected {sums['selected']} fields. {sums['skipped']} were skipped, "
                         f"{sums['failed_diagnostics']} failed diagnostics and {sums['passed_diagnostics']} passed. "
                         f"The 95% delay interval covered the injected value in {sums['delay_covered']} passing fits. "
                         + link(mcmc, "MCMC results") + ".")
        demo = f/"high_count_demo"/"width_comparison.csv"
        if demo.is_file():
            for r in read_csv(demo):
                lines.append(f"- Individual {r['total_photons']}-photon demonstration, {r['width_search']}. "
                         f"Center error {float(r['center_error']):.2f} arcsec, radius error {float(r['relative_radius_error']):.2%}. "
                         + link(demo, "Saved fit") + ".")
        real = f/"real_control"/"real_results.csv"
        if real.is_file():
            for r in read_csv(real):
                lines.append(f"- Real observation, {r['method']}. Fitted radius {float(r['fit_radius'])/60:.2f} arcmin, "
                             f"source offset {float(r['reference_center_error']):.2f} arcsec. {r['status']}. "
                             + link(real, "Real-data candidates") + ".")
    lines.extend(["", "## Reading the CSV files", "",
        "- detector_results.csv has one row per study, N, S, method and K. Probability columns include counts, denominators, rates and pointwise 95% binomial confidence intervals. Error columns use available fits and report their own sample sizes. Center and radius bias are in arcseconds. Relative radius errors are fractions.",
        "- The global p-value compares the winning score to the full-search null distribution with the plus-one rank and conservative handling of ties. Score cutoffs are strict. The angular ranking has its own score and an empty radial local-p cutoff.",
        "- False-positive counts repeat across S within a fixed search. Each null sky contributes once to its validation rate. Evaluations at different K and methods share skies.",
        "- minimum_candidate_centers.csv gives the targets, the development choice and independent test results. A blank K for a radial method means no tested K qualified. The angular method was evaluated at a single K and has no minimum-K estimate.",
        "- sensitivity_limits.csv is the pooled analysis. It gives the smallest measured S reaching a target at top_all, K = 100, including counts and pointwise intervals. A blank S indicates an unreached target.",
        "- sensitivity_limits_refined.csv gives the corresponding crossings for the refined studies used in the presentation. sensitivity_points_refined.csv gives the underlying per-signal counts, rates and 95% binomial confidence intervals, with seed offsets and source folders.",
        "", "## Study inventory", ""])
    lines.extend(f"- {f.name} — included." for f in folders)
    lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent,
                        help="project directory containing results_* folders")
    parser.add_argument("--output-dir", type=Path, help="default: Results_Summary inside the project")
    parser.add_argument("--case", nargs=5, metavar=("STUDY","N","S","METHOD","K"),
                        help="print one completed setting to the terminal without writing tables")
    args = parser.parse_args()
    records, decisions, limits, folders, notes = collect_results(args.project)
    if args.case:
        show_case(records, args.case)
        return
    out = args.output_dir or args.project/"Results_Summary"
    points, refined = presentation_sensitivity(records)
    report = overview(records, decisions, limits, folders, notes, out)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        stage = Path(stage)
        write_csv(stage/"detector_results.csv", records)
        write_csv(stage/"minimum_candidate_centers.csv", decisions)
        write_csv(stage/"sensitivity_limits.csv", limits)
        write_csv(stage/"sensitivity_limits_refined.csv", refined)
        write_csv(stage/"sensitivity_points_refined.csv", points)
        (stage/"results_overview.md").write_text(report, encoding="utf-8")
        for path in stage.iterdir():
            os.replace(path, out/path.name)
    print(report)
    print(f"Saved tables to {out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Could not summarize the saved results: {error}")
