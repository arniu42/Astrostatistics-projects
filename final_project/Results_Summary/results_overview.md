# Circle detection results

N is the total photon count. S is the injected ring count. K is the maximum number of possible centers examined.

## Reference detector

These are separate calibrations for top_all at K = 100. A true positive is a significant result on a ring-present sky. A correct detection also recovers the injected center and radius. The false-positive rate uses independent background-only skies. Signal-present rates below combine the study’s tested signal strengths, weighted by the number of skies.

| Seed offset | N | Global p ≤ | Local p strictly below | False alarms | True positives | Correct detections |
|---:|---:|---:|---:|---|---|---|
| 2000000 | 150 | 0.05 | 5.08e-05 | 0/50 (0.0%, 95% CI 0.0%–7.1%) | 207/240 (86.2%) | 196/240 (81.7%) |
| 2000000 | 300 | 0.05 | 1.69e-05 | 2/50 (4.0%, 95% CI 1.1%–13.5%) | 157/240 (65.4%) | 146/240 (60.8%) |
| 3000000 | 500 | 0.05 | 1.69e-05 | 6/50 (12.0%, 95% CI 5.6%–23.8%) | 81/100 (81.0%) | 74/100 (74.0%) |
| 3000000 | 1000 | 0.05 | 2.27e-06 | 3/50 (6.0%, 95% CI 2.1%–16.2%) | 66/100 (66.0%) | 64/100 (64.0%) |
| 4000000 | 500 | 0.05 | 5.65e-06 | 4/200 (2.0%, 95% CI 0.8%–5.0%) | 175/180 (97.2%) | 174/180 (96.7%) |
| 4000000 | 1000 | 0.05 | 1.88e-06 | 10/200 (5.0%, 95% CI 2.7%–9.0%) | 128/180 (71.1%) | 116/180 (64.4%) |

Across 1,040 independent held-out fields on these signal grids, 814 (78.3%) triggered a detection and 770 (74.0%) gave a significant circle with the correct geometry.

## How many centers were needed?

The development rule required a candidate near the true center in at least 95% of skies and a significant, geometrically correct ring in at least 80%. A tested K met both goals in 18/38 study and signal conditions.

Each entry gives the smallest tested K meeting both development targets for top_all. A dash means every tested K missed at least one target. Each study used independent test skies to check its selection.

| Seed offset | N | Injected photons S → minimum K |
|---:|---:|---|
| 2000000 | 150 | 8 → —, 10 → —, 12 → —, 14 → 10, 16 → 10, 18 → 10, 20 → 10, 25 → 10 |
| 2000000 | 300 | 8 → —, 10 → —, 12 → —, 14 → —, 16 → —, 18 → —, 20 → 50, 25 → 10 |
| 3000000 | 500 | 10 → —, 20 → —, 40 → 10, 70 → 10, 100 → 10 |
| 3000000 | 1000 | 10 → —, 20 → —, 40 → 250, 70 → 10, 100 → 10 |
| 4000000 | 500 | 20 → —, 24 → —, 28 → 50, 32 → 10, 36 → 10, 40 → 10 |
| 4000000 | 1000 | 20 → —, 24 → —, 28 → —, 32 → —, 36 → —, 40 → 50 |

## First tested signal count reaching each correct-detection rate (pooled studies)

Independent test counts are pooled only at equal N and S after each study applies its own calibration. The pooled confidence intervals are approximate because studies have separately estimated cutoffs. This is a supplementary analysis, not the presentation figure.

| N | 50% | 80% | 90% | 95% |
|---:|---:|---:|---:|---:|
| 150 | 10 | 12 | 12 | 14 |
| 300 | 14 | 16 | 18 | 18 |
| 500 | 20 | 24 | 24 | 24 |
| 1000 | 28 | 36 | 36 | 40 |

## Refined-study sensitivity (presentation)

The presentation uses seed offsets 2000000 (N = 150, 300) and 4000000 (N = 500, 1000), with 30 independent test fields per signal count. The first tested signal reaching a target is not an exact detection limit. The 95% binomial confidence intervals describe the uncertainty in each measured proportion, conditional on its calibrated detector.

| N | Seed offset | 50% | 80% | 90% | 95% |
|---:|---:|---:|---:|---:|---:|
| 150 | 2000000 | 10 | 12 | 12 | 14 |
| 300 | 2000000 | 14 | 16 | 18 | 18 |
| 500 | 4000000 | 20 | 20 | 24 | 24 |
| 1000 | 4000000 | 28 | 36 | 36 | 40 |

For N = 500 and S = 20, the refined study recovered 25/30 rings (83.3%). The coarse study recovered 14/20. Together these two studies recovered 39/50 (78.0%). The first tested signal reaching 80% is 20 in the refined study and 24 in the pooled analysis. Both tables are retained.

## Other saved results

- results_detection_limit_seed_2000000_optimized — [recovery by physical condition](../results_detection_limit_seed_2000000_optimized/physical_summary.csv), [recorded search times](../results_detection_limit_seed_2000000_optimized/runtime.csv), [annulus widths](../results_detection_limit_seed_2000000_optimized/width_comparison.csv).
- results_larger_detection_limit_seed_4000000_optimized — [recovery by physical condition](../results_larger_detection_limit_seed_4000000_optimized/physical_summary.csv), [recorded search times](../results_larger_detection_limit_seed_4000000_optimized/runtime.csv), [annulus widths](../results_larger_detection_limit_seed_4000000_optimized/width_comparison.csv).
- Extended MCMC selected 30 fields. 2 were skipped, 1 failed diagnostics and 27 passed. The 95% delay interval covered the injected value in 23 passing fits. [MCMC results](../results_larger_detection_limit_seed_4000000_optimized/mcmc_extended/mcmc_summary.csv).
- Individual 4600-photon demonstration, 5 arcsec only. Center error 3350.85 arcsec, radius error 14.15%. [Saved fit](../results_larger_detection_limit_seed_4000000_optimized/high_count_demo/width_comparison.csv).
- Individual 4600-photon demonstration, Multiscale widths. Center error 59.47 arcsec, radius error 0.51%. [Saved fit](../results_larger_detection_limit_seed_4000000_optimized/high_count_demo/width_comparison.csv).
- Real observation, top_radial. Fitted radius 78.91 arcmin, source offset 7997.84 arcsec. candidate only: not globally calibrated. [Real-data candidates](../results_larger_detection_limit_seed_4000000_optimized/real_control/real_results.csv).
- Real observation, peaks_angular. Fitted radius 36.22 arcmin, source offset 41.34 arcsec. candidate only: not globally calibrated. [Real-data candidates](../results_larger_detection_limit_seed_4000000_optimized/real_control/real_results.csv).
- results_larger_fields_seed_3000000_optimized — [recovery by physical condition](../results_larger_fields_seed_3000000_optimized/physical_summary.csv), [recorded search times](../results_larger_fields_seed_3000000_optimized/runtime.csv), [annulus widths](../results_larger_fields_seed_3000000_optimized/width_comparison.csv).

## Reading the CSV files

- detector_results.csv has one row per study, N, S, method and K. Probability columns include counts, denominators, rates and pointwise 95% binomial confidence intervals. Error columns use available fits and report their own sample sizes. Center and radius bias are in arcseconds. Relative radius errors are fractions.
- The global p-value compares the winning score to the full-search null distribution with the plus-one rank and conservative handling of ties. Score cutoffs are strict. The angular ranking has its own score and an empty radial local-p cutoff.
- False-positive counts repeat across S within a fixed search. Each null sky contributes once to its validation rate. Evaluations at different K and methods share skies.
- minimum_candidate_centers.csv gives the targets, the development choice and independent test results. A blank K for a radial method means no tested K qualified. The angular method was evaluated at a single K and has no minimum-K estimate.
- sensitivity_limits.csv is the pooled analysis. It gives the smallest measured S reaching a target at top_all, K = 100, including counts and pointwise intervals. A blank S indicates an unreached target.
- sensitivity_limits_refined.csv gives the corresponding crossings for the refined studies used in the presentation. sensitivity_points_refined.csv gives the underlying per-signal counts, rates and 95% binomial confidence intervals, with seed offsets and source folders.

## Study inventory

- results_detection_limit_seed_2000000_optimized — included.
- results_larger_detection_limit_seed_4000000_optimized — included.
- results_larger_fields_seed_3000000_optimized — included.
- results_detection_limit_seed_2000000_optimized_8_workers — repeat of results_detection_limit_seed_2000000_optimized using the same seeds, counted once.
