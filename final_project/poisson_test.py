"""Find the strongest radial photon excess among proposed circle centers.

The function is called poisson_test for compatibility with the notebooks.
It actually uses a conditional binomial test of Poisson photon counts:
compare a trial ring with two nearby background annuli (called controls).
This accounts for the uncertainty in the measured background.

Reading order:
    disk_quadrant, square_annulus_area: calculate observable geometric areas.
    usable_area: choose the correct area calculation for the observation.
    count_photons: count photons within radial boundaries.
    poisson_test: search centers, radii and widths and rank by local p-value.

All coordinates and radii are in arcsec; areas are in square arcsec.
The returned p-value is local, not corrected for the full search. Calibrate
that search with background-only simulations before claiming a detection.
Angular support is checked separately in analysis_functions.py. The radial
record helpers below let simulations reuse already-scored annuli. The two
legacy Poisson functions at the end are retained for reference only.
"""

import numpy as np
import warnings
from scipy.stats import binom, poisson  # poisson is for the legacy functions below.
from tqdm import tqdm
import io
from contextlib import redirect_stdout
from scipy.special import logsumexp, ndtri_exp

# -----------------------------------------------------------------------------
# 1. Geometry helpers: calculate the part of an annulus we can actually observe.
# -----------------------------------------------------------------------------

def disk_quadrant(x, y, r):
    """Signed overlap area of a disk with a rectangle from (0, 0) to (x, y).

    The disk is centered at (0, 0). x and y are rectangle corner coordinates;
    r is a radius or an array of radii. The sign is positive when x and y have
    the same sign and negative when they have opposite signs. This convention
    lets square_annulus_area add and subtract the four corner areas.
    """
    # First work with positive lengths. No part of the disk extends past r.
    a = np.minimum(abs(x), r)
    b = np.minimum(abs(y), r)

    # The circle height is sqrt(r^2 - z^2) at horizontal position z.
    # From 0 to t the rectangle height b fits inside the disk. Beyond t,
    # the circle edge is lower than b, so we integrate the curved boundary.
    t = np.minimum(a, np.sqrt(np.maximum(0, r*r - b*b)))

    # Use 1 instead of 0 in the denominator when r = 0 to avoid 0/0.
    # The final area is still zero for a disk of zero radius.
    safe_r = np.where(r > 0, r, 1.0)

    # Antiderivative of sqrt(r^2 - z^2), used to calculate the curved area.
    # maximum and clip protect against small floating-point rounding errors.
    def integral(z):
        return 0.5 * (z*np.sqrt(np.maximum(0, r*r-z*z)) +
                      r*r*np.arcsin(np.clip(z/safe_r, 0, 1)))

    # Rectangle area up to t + curved area from t to a; restore the sign.
    return np.sign(x)*np.sign(y)*(b*t + integral(a)-integral(t))


def square_annulus_area(center, inner, outer, field_side):
    """Calculate annulus areas inside an unmasked square centered at (0, 0).

    center: [x, y] of the proposed circle, not necessarily inside the field.
    inner, outer: matching 1D arrays of inner and outer radii (0 <= inner < outer).
    field_side: full side length of the observed square, not its half-length.
    Returns an array of observable areas. This is geometry, not a background
    estimate. It does not account for source masks or exposure variations.
    """
    x, y = center

    # Shift coordinates so the proposed center is at (0, 0).
    # x0, x1, y0, y1 are the square edges in these shifted coordinates.
    x0, x1 = -field_side/2-x, field_side/2-x
    y0, y1 = -field_side/2-y, field_side/2-y
    inner, outer = np.asarray(inner, dtype=float), np.asarray(outer, dtype=float)
    full = np.pi*(outer**2-inner**2)

    # If the outer disk fits inside the square, the annulus is fully observed.
    # Use the simple area formula and avoid the more expensive intersection.
    complete = outer <= min(-x0, x1, -y0, y1)
    if np.all(complete):
        return full

    # For a disk of radius r, add/subtract the four signed corner areas
    # (inclusion-exclusion) to obtain only the part inside the square.
    def disk(r):
        return (disk_quadrant(x1,y1,r)-disk_quadrant(x0,y1,r)
                -disk_quadrant(x1,y0,r)+disk_quadrant(x0,y0,r))

    area = full.copy()
    cut = ~complete

    # For annuli not fully inside the square, subtract the inner disk's
    # observed area from the outer disk's observed area.
    # Clip tiny numerical errors so the result stays between 0 and full area.
    area[cut] = np.clip(disk(outer[cut])-disk(inner[cut]), 0, full[cut])

    # Find the nearest and farthest distances from the center to the square.
    # If the annulus misses the square entirely, its observable area is zero.
    nearest = np.hypot(max(x0,-x1,0), max(y0,-y1,0))
    farthest = np.hypot(max(abs(x0),abs(x1)), max(abs(y0),abs(y1)))
    area[(outer <= nearest) | (inner >= farthest)] = 0.0
    return area


def usable_area(center, inner, outer, field_side=None, effective_area=None):
    """Choose the area calculation; return one area per radial interval.

    field_side: known side length of a centered, unmasked simulated square.
    effective_area: a function supplied by the caller for masked/real data.
        It must accept (center, inner, outer) and return matching areas.
    Supply only one of these. If neither is given, assume complete annuli.
    NaN areas from a supplied function mark intervals that cannot be tested.
    """
    # Allow lists as well as arrays when calling this helper directly.
    inner = np.asarray(inner, dtype=float)
    outer = np.asarray(outer, dtype=float)
    if field_side is not None and effective_area is not None:
        raise ValueError("Supply field_side OR effective_area, not both.")

    if field_side is not None:
        # Simulations: correct for the edges of the known square field.
        area = square_annulus_area(center, inner, outer, field_side)
    elif effective_area is not None:
        # Real/masked data: use the supplied footprint and mask calculation.
        area = np.asarray(effective_area(center, inner, outer), dtype=float)
    else:
        # Complete, unmasked annuli: ordinary outer disk minus inner disk.
        area = np.pi * (outer**2 - inner**2)

    # Each interval needs one nonnegative area. NaN is allowed and will be
    # excluded by poisson_test. Infinite or negative areas indicate an error.
    if area.shape != inner.shape or np.isinf(area).any() or np.any(area < 0):
        raise ValueError("Usable areas must be matching nonnegative arrays or NaN.")
    return area


def count_photons(distances, inner, outer):
    """Count photons satisfying inner <= distance < outer for each interval.

    distances must already be sorted in increasing order. inner and outer
    may be arrays, so we can count many annuli at once.
    """
    # searchsorted finds the index of the first distance >= each boundary.
    # Subtract the two indices to count photons in the interval. A photon
    # exactly on the inner edge is included; one on the outer edge is not.
    # Example: [100, 200, 300, 400, 500], inner=200, outer=500 -> 3 photons.
    return (np.searchsorted(distances, outer, side="left")
            - np.searchsorted(distances, inner, side="left"))


# -----------------------------------------------------------------------------
# 2. Main function: search for the strongest local radial excess.
# -----------------------------------------------------------------------------

def poisson_test(
    points,
    top_candidate_centers,
    top_candidate_votes,
    dr,
    min_test_radius,
    max_test_radius,
    *,
    annulus_widths=None,
    effective_area=None,
    field_side=None,
    area_per_point=None,
    min_area_samples=32,
    background_width_factor=1.0,
    background_gap_factor=0.5,
    require_median_vote=False,
    return_results=False,
    show_progress=False,
):
    """Test proposed circle centers and return the best radial ring candidate.

    For each eligible center, try the supplied widths and a grid of radii.
    For every trial ring, count photons in the ring and two nearby controls,
    calculate the observable areas, and compute the local binomial p-value.
    Among valid trials with a positive excess, the smallest p-value wins.

    Parameters (distances in arcsec)
    --------------------------------
    points : (N, 2) array
        Observed photon coordinates, after applying any sky/source masks.
    top_candidate_centers : list or array of [x, y]
        Possible centers from the voting histogram. Only these are tested.
    top_candidate_votes : list or array
        Voting scores for those centers, in the same order. Votes affect
        eligibility only if require_median_vote is True, not the p-value.
    dr : positive number
        Step between trial radii. If annulus_widths is None, also the width.
        Current notebooks use 5; 2-10 is an exploratory range for these
        widths. A smaller step adds more overlapping trials, not finer
        center cells.
    min_test_radius, max_test_radius : numbers
        Lower and upper limits on the radius of the middle of the ring.
        Current example: 120 to 5000. With dr=5 the grid is 122.5, 127.5, ...
        4997.5, not the exact endpoints. Controls can extend beyond these limits.
        Choose radius limits for the science target, not as universal settings.
    annulus_widths : sequence of positive numbers, or None
        FULL radial thickness (outer radius minus inner radius).
        Generated example: [20, 40, 80, 100, 160, 200, 400]. The real notebook
        uses 150 instead of 160. Test widths that cover the expected thickness
        and possible displacement of the trial center. None means [dr].
    field_side : positive number, or None
        Full side of the unmasked simulated square centered at (0, 0).
        Set it equal to random_points_region in the generator. Do not use the
        photon bounding box or the padded center-search region instead.
        All three annuli are corrected for the square's edges automatically.
    effective_area : callable, or None
        Function for calculating usable annulus areas in real/masked data.
        Example: masked_background.effective_area from analysis_functions.py.
        It accepts (center, inner_radii, outer_radii) and returns matching
        areas, with NaN for unavailable intervals. Use field_side OR this
        argument. If neither is provided, assume complete, unmasked annuli.
    area_per_point : positive number, or None
        Original area represented by one artificial area sample, when using
        a sampled effective_area. Leave None for exact square/full areas.
    min_area_samples : positive integer, default 32
        Minimum artificial area samples in each of the three annuli. Used only
        with area_per_point. This is an area-resolution check, not a photon cut.
        Compare 32-128 with sufficiently dense area sampling if needed.
    background_width_factor : positive number, default 1.0
        Width of each control divided by the trial ring width.
        Wider controls give more background counts but sample farther away.
        Factors of 0.5-2 are examples to investigate, not validated limits.
    background_gap_factor : nonnegative number, default 0.5
        Gap on each side of the ring divided by the ring width.
        Gaps reduce leakage of ring photons into the background controls.
        Factors of 0-1 are examples to investigate.
        With the defaults, a trial at radius 2200 and width 400 gives:
          inner control [1400, 1800), ring [2000, 2400),
          outer control [2600, 3000). Both controls must have nonnegative
          radii, so with these factors the trial radius must be >= 2*width.
    require_median_vote : bool, default False
        True skips centers with votes below the median of the supplied list.
    return_results : bool, default False
        True also returns a list of candidate dictionaries sorted by local
        p-value, containing the best radius per eligible center/width.
    show_progress : bool, default False
        True displays a progress bar over the candidate centers.

    Returns
    -------
    Seven values, in the existing notebook order:
        center, radius, local_z, local_p, observed, expected, center_vote
    expected is the estimated background count in the ring using the controls.
    local_z is the one-sided Gaussian-equivalent value of the local p-value.
    If there is no valid positive excess, returns
        (None, None, -np.inf, None, None, None, None).
    With return_results=True, returns (seven_values, records).

    Assumptions
    -----------
    The null model assumes the same photon density in the ring and controls
    after area corrections. Exposure changes or other background structure
    can violate this assumption. The winning local p-value ranks candidates;
    it does not establish global significance after testing many annuli.
    """
    # STEP 1: Check inputs before doing any calculations.
    # Convert lists to NumPy arrays so we can work on many trials at once.
    points = np.asarray(points, dtype=float)
    centers = np.asarray(top_candidate_centers, dtype=float)
    votes = np.asarray(top_candidate_votes, dtype=float)
    # Each photon must have two finite coordinates [x, y].
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all()):
        raise ValueError("points must contain at least three finite [x, y] rows.")
    # There must be one voting score per proposed center.
    if (centers.ndim != 2 or centers.shape[1] != 2 or len(centers) == 0
            or votes.shape != (len(centers),)
            or not np.isfinite(centers).all() or not np.isfinite(votes).all()):
        raise ValueError("Supply matching finite candidate centers and votes.")
    # Check radius limits, radial step, and background-control settings.
    if (not np.isfinite([dr, min_test_radius, max_test_radius]).all()
            or dr <= 0 or min_test_radius < 0
            or max_test_radius <= min_test_radius):
        raise ValueError("Require dr > 0 and 0 <= min_test_radius < max_test_radius.")
    if (not np.isfinite([background_width_factor, background_gap_factor]).all()
            or background_width_factor <= 0 or background_gap_factor < 0):
        raise ValueError("Control width factor must be positive; gap factor nonnegative.")
    # Use either a known square or a custom area function, not both.
    if effective_area is not None and not callable(effective_area):
        raise TypeError("effective_area must be a callable or None.")
    if field_side is not None:
        if not np.isfinite(field_side) or field_side <= 0:
            raise ValueError("field_side must be positive and finite.")
        if effective_area is not None:
            raise ValueError("Supply field_side OR effective_area, not both.")
        # Every photon must be within the stated square observation field.
        if np.any(np.abs(points) > field_side/2):
            raise ValueError("Some photons are outside the specified square field.")
    # Check settings used for numerically sampled areas.
    if (isinstance(min_area_samples, (bool, np.bool_))
            or not isinstance(min_area_samples, (int, np.integer))
            or min_area_samples < 1):
        raise ValueError("min_area_samples must be a positive integer.")
    if area_per_point is not None:
        if not np.isfinite(area_per_point) or area_per_point <= 0:
            raise ValueError("area_per_point must be positive and finite.")
        if effective_area is None:
            raise ValueError("area_per_point requires an effective_area callable.")

    # If no width list is supplied, use dr as the single trial width.
    widths = np.asarray([dr] if annulus_widths is None else annulus_widths, dtype=float)
    if (widths.ndim != 1 or len(widths) == 0
            or not np.isfinite(widths).all() or np.any(widths <= 0)):
        raise ValueError("annulus_widths must be positive full widths.")
    widths = np.unique(widths)  # Sort widths and remove duplicates.
    if effective_area is None and field_side is None:
        warnings.warn(
            "Using full annulus areas. For a simulated square, supply field_side. "
            "For masked real data, supply effective_area and area_per_point.",
            RuntimeWarning, stacklevel=2,
        )

    # Small sampled areas may be inaccurate. Require enough area samples.
    # For exact areas, use zero as the minimum; each area must still be > 0.
    minimum_area = 0.0 if area_per_point is None else min_area_samples * area_per_point
    # Without the median restriction, all supplied centers are eligible.
    vote_limit = np.median(votes) if require_median_vote else -np.inf
    best = None          # Best ring found across the entire search.
    records = []         # Best ring for each center/width, if requested.
    trials_tested = 0    # Number of usable annulus trials.
    centers_tested = 0   # Number of eligible centers visited.
    # Pair each proposed center with its voting score.
    center_iterator = zip(centers, votes)
    if show_progress:
        from tqdm.auto import tqdm
        center_iterator = tqdm(center_iterator, total=len(centers), desc="Testing shortlisted centers")

    # STEP 2: Visit each eligible center and calculate photon distances.
    for center, vote in center_iterator:
        if vote < vote_limit:
            continue  # Skip this center if it fails the vote restriction.
        centers_tested += 1
        # Distance = sqrt((x-x_center)^2 + (y-y_center)^2).
        # Sort once for this center, then reuse for every radius and width.
        distances = np.sort(np.linalg.norm(points - center, axis=1))

        for width in widths:
            # STEP 3: Define the trial ring and two background controls.
            # radius is an array of trial midpoints; neighboring values are
            # separated by dr. All boundary arrays below match this grid.
            radius = np.arange(dr / 2.0, max_test_radius + dr, dr)
            radius = radius[(radius >= min_test_radius) & (radius <= max_test_radius)]
            # Control widths and gaps are measured relative to the ring width.
            gap = background_gap_factor * width
            control_width = background_width_factor * width
            # Ring boundaries: R - w/2 and R + w/2.
            ring_inner = radius - width / 2.0
            ring_outer = radius + width / 2.0
            # Inner control: move inward by the gap, then by control_width.
            inner_control_outer = ring_inner - gap
            inner_control_inner = inner_control_outer - control_width
            # Outer control: move outward by the gap, then by control_width.
            outer_control_inner = ring_outer + gap
            outer_control_outer = outer_control_inner + control_width
            # Both controls are required. Skip trial radii whose inner
            # control would extend to a negative radius.
            keep = inner_control_inner >= 0
            # Apply the same mask to every boundary array.
            radius = radius[keep]
            ring_inner, ring_outer = ring_inner[keep], ring_outer[keep]
            inner_control_inner = inner_control_inner[keep]
            inner_control_outer = inner_control_outer[keep]
            outer_control_inner = outer_control_inner[keep]
            outer_control_outer = outer_control_outer[keep]
            if len(radius) == 0:
                continue

            # STEP 4: Count photons and measure the usable area of each region.
            # The helpers are defined above, outside poisson_test. Each call
            # returns an array with one value per trial radius.
            n_ring = count_photons(distances, ring_inner, ring_outer)
            n_inner = count_photons(distances, inner_control_inner, inner_control_outer)
            n_outer = count_photons(distances, outer_control_inner, outer_control_outer)
            # Use the same area model for the ring and both controls.
            a_ring = usable_area(
                center, ring_inner, ring_outer,
                field_side=field_side, effective_area=effective_area
            )
            a_inner = usable_area(
                center, inner_control_inner, inner_control_outer,
                field_side=field_side, effective_area=effective_area
            )
            a_outer = usable_area(
                center, outer_control_inner, outer_control_outer,
                field_side=field_side, effective_area=effective_area
            )
            # Photons in a zero-area region indicate inconsistent masks or
            # inaccurate area sampling, not evidence for an infinite excess.
            for photons, area in [(n_ring, a_ring), (n_inner, a_inner), (n_outer, a_outer)]:
                if np.any((area == 0) & (photons > 0)):
                    raise ValueError("Photons found in zero modeled area. Check masks or area sampling.")
            # A trial is usable only if ALL three areas are finite, positive,
            # and meet the minimum area-resolution requirement.
            valid = np.ones(len(radius), dtype=bool)
            for area in [a_ring, a_inner, a_outer]:
                valid &= np.isfinite(area) & (area > 0) & (area >= minimum_area)
            if not np.any(valid):
                continue

            # STEP 5: Estimate the background photon count inside the ring.
            # Combine the counts and areas of the two controls.
            n_background = n_inner + n_outer
            a_background = a_inner + a_outer
            # Local background density = n_background / a_background.
            # Expected background in the ring = density * a_ring.
            # Keep NaN at invalid trials so they cannot be used by mistake.
            expected = np.full(len(radius), np.nan)
            expected[valid] = n_background[valid] * a_ring[valid] / a_background[valid]

            # STEP 6: Calculate the local p-value for every valid trial.
            # H0: ring and controls have the same underlying photon density.
            # H1: ring has a higher photon density.
            # Under H0, the counts in disjoint regions are Poisson counts.
            # Given their combined count, the ring count follows a binomial
            # distribution. The unknown background density cancels out.
            total = n_ring + n_background
            # p_ring is the probability that one photon in these three
            # regions lies in the ring under H0. It is NOT the p-value.
            p_ring = np.full(len(radius), np.nan)
            p_ring[valid] = a_ring[valid] / (a_ring[valid] + a_background[valid])
            if np.any(valid & ((p_ring <= 0) | (p_ring >= 1))):
                raise FloatingPointError("Unrepresentable area ratio; inspect usable areas.")
            log_p = np.full(len(radius), np.nan)
            # X ~ Binomial(total, p_ring). We want P(X >= n_ring), the chance
            # of seeing the observed ring count or more under H0.
            # sf(k) = P(X > k), so subtract 1 from the observed count.
            # Use logsf to store log(p) and rank very small probabilities.
            log_p[valid] = binom.logsf(n_ring[valid] - 1, total[valid], p_ring[valid])

            # If a tiny probability rounds to zero, logsf returns -inf.
            # Recalculate that tail by summing the individual binomial
            # probabilities in log space, so strong candidates can still be ranked.
            for k in np.flatnonzero(valid & np.isneginf(log_p)):
                possible_counts = np.arange(n_ring[k], total[k] + 1)
                log_p[k] = logsumexp(binom.logpmf(possible_counts, total[k], p_ring[k]))
            if not np.isfinite(log_p[valid]).all():
                raise FloatingPointError("Could not calculate a finite log probability.")
            trials_tested += int(valid.sum())  # Count usable radius trials.

            # STEP 7: Keep the radius with the smallest local p-value
            # for this particular center and width, among positive excesses.
            # Ignore tiny differences caused only by numerical rounding.
            tolerance = 1e-12 * np.maximum(1.0, expected)
            # Require more observed ring photons than estimated background.
            excess = valid & (n_ring - expected > tolerance)
            if not np.any(excess):
                continue
            # Set ineligible entries to +inf so argmin cannot select them.
            # The index k identifies the winning trial radius.
            k = int(np.argmin(np.where(excess, log_p, np.inf)))
            # Save one dictionary for the winning radius of this center/width.
            # local_z converts the local p-value into Gaussian-equivalent sigma.
            # Keep log_p even if exp(log_p) rounds to zero; use it for ranking.
            result = {
                # Circle geometry and voting score.
                "center": center.copy(), "center_vote": float(vote),
                "radius": float(radius[k]), "width": float(width),
                "inner_radius": float(ring_inner[k]), "outer_radius": float(ring_outer[k]),
                # Ring and control photon counts.
                "observed": int(n_ring[k]), "expected": float(expected[k]),
                "inner_control_count": int(n_inner[k]), "outer_control_count": int(n_outer[k]),
                # Radial boundaries and observable areas of the three regions.
                "inner_control_bounds": (float(inner_control_inner[k]), float(inner_control_outer[k])),
                "outer_control_bounds": (float(outer_control_inner[k]), float(outer_control_outer[k])),
                "ring_area": float(a_ring[k]),
                "inner_control_area": float(a_inner[k]), "outer_control_area": float(a_outer[k]),
                # Measured densities in the individual background controls.
                "inner_control_density": float(n_inner[k] / a_inner[k]),
                "outer_control_density": float(n_outer[k] / a_outer[k]),
                # Local statistical quantities, not global detection significance.
                "local_z": float(-ndtri_exp(log_p[k])),
                "p_value": float(np.exp(log_p[k])), "log_p_value": float(log_p[k]),
            }
            # Save extra candidate records only if requested.
            if return_results:
                records.append(result)
            # Update the overall winner only if this p-value is smaller.
            if best is None or result["log_p_value"] < best["log_p_value"]:
                best = result

    # STEP 8: Report the overall winner. Keep the original seven-value
    # return format so the existing plotting and refinement cells still work.
    if return_results:
        # Sort records from strongest (smallest p) to weakest.
        records.sort(key=lambda row: row["log_p_value"])
        # Attach the count of all usable trials to each retained record.
        for row in records:
            row["total_annuli_tested"] = trials_tested
    print("Centers / usable annuli tested:", centers_tested, "/", trials_tested)
    # A missing candidate is a valid result, not a failed Python calculation.
    if best is None:
        print("No usable annulus with a positive excess. No circle returned.")
        values = (None, None, -np.inf, None, None, None, None)
    else:
        values = (best["center"], best["radius"], best["local_z"], best["p_value"],
                  best["observed"], best["expected"], best["center_vote"])
        print("Best candidate center:", best["center"])
        print("Radius / full width:", best["radius"], "/", best["width"])
        print("Ring photons / estimated local background:", best["observed"], "/", best["expected"])
        print("Inner / outer control photons:", best["inner_control_count"], "/", best["outer_control_count"])
        print("LOCAL p-value / log(p):", best["p_value"], "/", best["log_p_value"])
        print("Nominal LOCAL Gaussian-equivalent Z:", best["local_z"])
        print("Inspect the radial profile and controls; this search is not globally calibrated.")
    # The caller can request the winner alone, or the winner and records.
    return (values, records) if return_results else values

#--------------------------------------------------------------------------------------------------------------



# -----------------------------------------------------------------------------
# Reuse radial records in repeated simulations and angular ranking.
# -----------------------------------------------------------------------------
def radial_search(points, centers, votes, dr, min_radius, max_radius, *,
                  widths, field_side=None, effective_area=None, weight=None,
                  min_area_samples=32, background_width_factor=1.0,
                  background_gap_factor=0.5, show_progress=False):
    """Return sorted candidate records without repeating diagnostic prints.

    Test every supplied center once. Later eligible_records can select smaller
    K lists or apply a median-vote gate without recalculating the same annuli.
    Use field_side for unmasked simulations, effective_area for masked data.
    """
    if len(centers) == 0:
        return []
    with redirect_stdout(io.StringIO()):
        _, records = poisson_test(
            points, centers, votes, dr, min_radius, max_radius,
            annulus_widths=widths, field_side=field_side, effective_area=effective_area,
            area_per_point=weight, min_area_samples=min_area_samples,
            background_width_factor=background_width_factor,
            background_gap_factor=background_gap_factor,
            require_median_vote=False, return_results=True, show_progress=show_progress)
    return records


def eligible_records(centers, votes, records, k, use_median=False):
    """Reuse already-scored records for the first k centers.

    The median is calculated from this smaller list, not the largest list.
    Return (shortlisted centers, eligibility mask, sorted eligible records).
    """
    centers = centers[:k]
    votes = votes[:k]
    eligible = np.ones(len(centers), dtype=bool)
    if use_median and len(votes) > 0:
        # Only centers with votes at least as large as the median of the current shortlist are eligible.
        eligible = votes >= np.median(votes)
    # A set holds all allowed center coordinate pairs (no duplicates).
    allowed = set()
    for i in range(len(centers)):
        if eligible[i]:
            allowed.add(tuple(centers[i]))
    selected = []
    for record in records:
        if tuple(record['center']) in allowed:
            selected.append(record)
    # The input records were already sorted by log(p); order is unchanged.
    return centers, eligible, selected


def distinct_radial_candidates(records, number_to_review):
    """Keep the best radial record at each center, in radial-score order."""
    if number_to_review < 1:
        raise ValueError("number_to_review must be positive.")
    candidates = []
    seen_centers = set()
    for record in records:
        key = tuple(record['center'])
        if key in seen_centers:
            continue
        seen_centers.add(key)
        candidates.append(record)
        if len(candidates) == number_to_review:
            break
    return candidates


# Legacy statistical tests (kept for reference, not used in the notebooks).
# Poisson test for candidate centers version 2.
def poisson_test_old(
    points, top_candidate_centers, top_candidate_votes,
    dr, min_test_radius, max_test_radius, *,
    background_model=None, annulus_widths=None,
    require_median_vote=True, return_results=False, show_progress=False,
):
    """OLDER ALTERNATIVE: fixed-mean Poisson comparison, unused by both notebooks.

    Use poisson_test (above) for the active local-background method. This older
    function treats supplied expected counts as fixed; without a model it uses
    one density for the entire photon bounding rectangle. It does not estimate
    nearby background with the two control annuli used by the active method.

    Parameter guide: dr > 0; 0 <= min_test_radius < max_test_radius;
    annulus_widths are positive full widths, all in arcseconds. Defaults here
    include require_median_vote=True, unlike the active notebook calls. For
    practical search ranges, see the active function's documentation. Leave
    this unused function alone when adjusting the current notebook workflow.

    Rank candidate annuli by a local Poisson upper-tail probability.

    The first six arguments and the seven-value return are preserved.
    best_significance now means a ONE-SIDED LOCAL Gaussian-equivalent Z,
    not (observed - expected) / sqrt(expected). No global significance or
    automatic detection threshold is supplied by this function.

    background_model(center, inner_radii, outer_radii) may supply the
    expected counts for those SAME annuli after the observation/source
    masks. It must return nonnegative counts, or NaN to exclude an annulus.
    Without it, the original uniform-background approximation is retained
    WITH A WARNING. That fallback is not a real-data background correction.

    annulus_widths=None keeps the original nonoverlapping dr-wide bins.
    An optional sequence tests overlapping annuli with those full widths;
    dr then controls the spacing between trial radii. All distances use
    the same units as points. More trials require new null calibration.

    return_results=True returns (usual_seven_values, sorted_results).
    The records describe coarse annuli, not the later least-squares fit.
    With return_results=False, only the winning record is retained, so searching
    a full center grid does not retain every center's radial curves in memory.
    show_progress=True displays progress through candidate centers.
    """
    import warnings
    from scipy.special import ndtri_exp

    points = np.asarray(points, dtype=float)
    centers = np.asarray(top_candidate_centers, dtype=float)
    votes = np.asarray(top_candidate_votes, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all()):
        raise ValueError("points must contain at least three finite [x, y] rows.")
    if (centers.ndim != 2 or centers.shape[1] != 2 or len(centers) == 0
            or votes.shape != (len(centers),)
            or not np.isfinite(centers).all() or not np.isfinite(votes).all()):
        raise ValueError("Provide matching finite candidate centers and votes.")
    if (not np.isfinite([dr, min_test_radius, max_test_radius]).all()
            or dr <= 0 or min_test_radius < 0
            or max_test_radius <= min_test_radius):
        raise ValueError("Require dr > 0 and 0 <= min_test_radius < max_test_radius.")
    if background_model is not None and not callable(background_model):
        raise TypeError("background_model must be callable or None.")

    widths = np.array([dr] if annulus_widths is None else annulus_widths, dtype=float)
    if (widths.ndim != 1 or len(widths) == 0
            or not np.isfinite(widths).all() or np.any(widths <= 0)):
        raise ValueError("annulus_widths must be positive full widths.")
    widths = np.unique(widths)

    background_density = None
    if background_model is None:
        region_area = np.ptp(points[:, 0]) * np.ptp(points[:, 1])
        if region_area <= 0:
            raise ValueError("Cannot estimate density in a zero-area region.")
        background_density = len(points) / region_area
        warnings.warn(
            "No background map supplied: retaining the original global-density "
            "approximation. It ignores source-mask holes, field edges and "
            "exposure variations. These p-values are EXPLORATORY, not detections.",
            RuntimeWarning, stacklevel=2,
        )
        print("Exploratory global background density:", background_density)

    # This older function defaults to skipping below-median center votes.
    # Setting this to False tests all proposed centers; it is not a p-value cut.
    min_center_vote = np.median(votes) if require_median_vote else -np.inf
    all_results = []
    best = None
    total_trials = 0

    center_iterator = zip(centers, votes)
    if show_progress:
        center_iterator = tqdm(center_iterator, total=len(centers), desc="Testing centers")
    for candidate_center, center_vote in center_iterator:
        if center_vote < min_center_vote:
            continue
        radii = np.linalg.norm(points - candidate_center, axis=1)
        sorted_radii = np.sort(radii)

        for width in widths:
            if annulus_widths is None:
                # Preserve the original histogram edges and counting convention.
                r_edges = np.arange(0.0, radii.max() + dr, dr)
                if len(r_edges) < 2:
                    continue
                inner, outer = r_edges[:-1], r_edges[1:]
                r_centers = 0.5 * (inner + outer)
                radius_counts, _ = np.histogram(radii, bins=r_edges)
            else:
                # Optional: move a wider annulus in smaller dr-sized steps.
                r_centers = np.arange(dr / 2.0, max_test_radius + dr, dr)
                inner = r_centers - width / 2.0
                outer = r_centers + width / 2.0
                radius_counts = (
                    np.searchsorted(sorted_radii, outer, side="left")
                    - np.searchsorted(sorted_radii, inner, side="left")
                )

            annulus_areas = np.pi * (outer**2 - inner**2)
            valid = ((r_centers >= min_test_radius)
                     & (r_centers <= max_test_radius) & (inner >= 0))
            expected_counts = np.full(r_centers.shape, np.nan, dtype=float)
            if background_model is None:
                expected_counts[valid] = background_density * annulus_areas[valid]
            elif np.any(valid):
                modeled = np.asarray(
                    background_model(candidate_center, inner[valid], outer[valid]),
                    dtype=float,
                )
                if modeled.shape != inner[valid].shape:
                    raise ValueError("background_model returned the wrong array shape.")
                if np.isinf(modeled).any() or np.any(modeled < 0):
                    raise ValueError("Background counts must be nonnegative or NaN.")
                expected_counts[valid] = modeled

            # Zero expected counts with actual photons indicate a model/mask
            # mismatch or inadequate integration, not an infinite detection.
            if np.any(valid & (expected_counts == 0) & (radius_counts > 0)):
                raise ValueError(
                    "Photons found where modeled background is zero. Check the "
                    "map coverage, source mask, normalization and sampling."
                )
            valid &= np.isfinite(expected_counts) & (expected_counts > 0)
            if not np.any(valid):
                continue

            # Rank this older method by its Poisson probability, not by a residual.
            log_p = np.full(r_centers.shape, np.nan, dtype=float)
            log_p[valid] = poisson.logsf(
                radius_counts[valid] - 1, expected_counts[valid]
            )
            # Do not hide numerical underflow by clipping all extreme scores
            # to the same value. The helper recomputes those tails in log space.
            underflow = valid & np.isneginf(log_p)
            for k in np.flatnonzero(underflow):
                log_p[k] = _poisson_log_tail_underflow(
                    int(radius_counts[k]), float(expected_counts[k])
                )
            if np.isnan(log_p[valid]).any():
                raise FloatingPointError("A Poisson tail could not be evaluated.")
            total_trials += int(valid.sum())

            k = int(np.argmin(np.where(valid, log_p, np.inf)))
            if radius_counts[k] <= expected_counts[k]:
                continue  # No excess at this center/width; not a rejection threshold.
            local_z = float(-ndtri_exp(log_p[k]))
            p_local = float(np.exp(log_p[k]))  # May round to zero; retain log_p too.
            result = {
                "center": candidate_center.copy(),
                "center_vote": float(center_vote),
                "radius": float(r_centers[k]), "width": float(width),
                "inner_radius": float(inner[k]), "outer_radius": float(outer[k]),
                "observed": int(radius_counts[k]),
                "expected": float(expected_counts[k]),
                "p_value": p_local, "log_p_value": float(log_p[k]),
                "significance": local_z, "local_z": local_z,
                "score": float(-log_p[k]),
                "r_centers": r_centers, "radius_counts": radius_counts,
                "expected_counts": expected_counts,
                "log_p_curve": log_p, "valid_radius": valid,
                "background_kind": ("global approximation" if background_model is None
                                    else "supplied expected-count model"),
            }
            if return_results:
                all_results.append(result)
            # Strict inequality preserves the original first-result tie handling.
            if best is None or result["log_p_value"] < best["log_p_value"]:
                best = result

    # Retain all curves only when explicitly requested for diagnostics.
    if return_results:
        all_results.sort(key=lambda result: result["log_p_value"])
        for result in all_results:
            result["total_annuli_tested"] = total_trials
    if best is None:
        print("No usable annulus with a positive excess; no candidate returned.")
        best_values = (None, None, -np.inf, None, None, None, None)
    else:
        best["total_annuli_tested"] = total_trials
        best_values = (best["center"], best["radius"], best["local_z"],
                       best["p_value"], best["observed"], best["expected"],
                       best["center_vote"])
        print("Best candidate center:", best["center"])
        print("Best candidate radius / annulus width:", best["radius"], best["width"])
        print("Observed / expected photons:", best["observed"], best["expected"])
        print("Nominal LOCAL Gaussian-equivalent Z:", best["local_z"])
        print("LOCAL Poisson p-value / log(p):", best["p_value"], best["log_p_value"])
        print("Annuli tested:", total_trials, "(correlated and data-selected trials)")
        print("A candidate is not a detection; background and full-search calibration are required.")
    return (best_values, all_results) if return_results else best_values

#--------------------------------------------------------------------------------------------------------------

def _poisson_log_tail_underflow(observed, expected):
    """Numerical helper for the UNUSED fixed-mean poisson_test above.

    Return log(P(X >= observed)) when the probability is too small for the
    usual floating-point calculation. observed is a photon count and expected
    is a positive mean, with observed > expected. Sum successive tail terms
    relative to the first term, then add their log to its log probability.
    The iteration cap and machine precision below are numerical safeguards;
    they are not circle-search settings.
    """
    if observed <= expected or expected <= 0:
        raise FloatingPointError("Unexpected Poisson underflow; inspect inputs.")
    # Tail = pmf(observed) * [1 + mu/(n+1) + mu^2/((n+1)(n+2)) + ...].
    term = total = 1.0
    for j in range(1, 100000):
        term *= expected / (observed + j)
        total += term
        if term <= np.finfo(float).eps * total:
            return float(poisson.logpmf(observed, expected) + np.log(total))
    raise FloatingPointError("Poisson tail series did not converge.")

#--------------------------------------------------------------------------------------------------------------

# Poisson test for candidate centers version 1.
def poisson_test_very_old(points, top_candidate_centers, top_candidate_votes, dr, min_test_radius, max_test_radius):
    """LEGACY METHOD: retained for reference; neither attached notebook calls it.

    Estimate one field-wide density, count dr-wide radial bins, and rank them
    by (observed - expected) / sqrt(expected). Only after ranking, calculate
    the Poisson tail. Centers below the median vote cannot win.

    All lengths use the points' unit (arcsec); dr must be positive and radius
    limits ordered and nonnegative. This legacy function has fewer input checks.
    Its returned "significance" is a standardized residual, unlike the local Z
    returned by the active function. Skip this code when learning the current
    workflow; changing it cannot change either attached notebook's result.
    """
    best_center = None
    best_radius = None
    best_significance = -np.inf
    best_p_value = None
    best_observed = None
    best_expected = None
    best_center_vote = None

    all_results = []

    # Estimate global background photon surface density
    # This assumes the selected photons are roughly uniformly distributed over the rectangular region
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()
    background_density = len(points) / ((x_max - x_min) * (y_max - y_min))
    print("Background density:", background_density)

    min_center_vote = np.percentile(top_candidate_votes, 50)  # Median vote; legacy gate.

    for candidate_center, center_vote in zip(top_candidate_centers, top_candidate_votes):
        #Distance of every photon from a candidate center
        radii = np.sqrt(
            (points[:, 0] - candidate_center[0])**2
            + (points[:, 1] - candidate_center[1])**2)

        # Radial bins
        r_edges = np.arange(0, radii.max() + dr, dr)
        r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])

        # Count photons in each annulus
        radius_counts,_ = np.histogram(radii, bins=r_edges)

        # Area of each annulus
        annulus_areas = np.pi * (r_edges[1:]**2 - r_edges[:-1]**2)

        # Expected number of random/background photons in each annulus
        expected_counts = background_density * annulus_areas
        valid_expected_counts = expected_counts > 0

        # Compute Poisson-like significance for each annulus:
        # significance = (observed - expected) / sqrt(expected)
        # This standardized excess is not itself an exact Gaussian detection sigma.
        significance = np.full_like(expected_counts, -np.inf, dtype=float)
        significance[valid_expected_counts] = (radius_counts[valid_expected_counts] - expected_counts[valid_expected_counts]) / np.sqrt(expected_counts[valid_expected_counts])

        # Apply the user-supplied radius interval.
        valid_radius = ((r_centers >= min_test_radius) & (r_centers <= max_test_radius))

        # If no valid radii exist, skip this center
        if not np.any(valid_radius):
            continue

        # Find strongest radial excess for this center
        best_bin_for_this_center = np.argmax(np.where(valid_radius, significance, -np.inf))

        candidate_radius_for_this_center = r_centers[best_bin_for_this_center]
        significance_for_this_center = significance[best_bin_for_this_center]
        observed_for_this_center = radius_counts[best_bin_for_this_center]
        expected_for_this_center = expected_counts[best_bin_for_this_center]

        # Exact Poisson p-value:
        # probability that random background alone produces observed or more photons
        # sf(N - 1) includes N in the tail; this is not corrected for the full search.
        p_value_for_this_center = poisson.sf(observed_for_this_center - 1, expected_for_this_center)

        # Store results for this candidate
        result = {
            "center": candidate_center,
            "center_vote": center_vote,
            "radius": candidate_radius_for_this_center,
            "significance": significance_for_this_center,
            "p_value": p_value_for_this_center,
            "observed": observed_for_this_center,
            "expected": expected_for_this_center,
            "r_centers": r_centers,
            "radius_counts": radius_counts,
            "expected_counts": expected_counts,
            "significance_curve": significance,
        }

        all_results.append(result)

        # Update global best result
        # Choose the largest residual among centers passing the median vote gate.
        if (center_vote >= min_center_vote and significance_for_this_center > best_significance ):
            best_center = candidate_center
            best_radius = candidate_radius_for_this_center
            best_significance = significance_for_this_center
            best_p_value = p_value_for_this_center
            best_observed = observed_for_this_center
            best_expected = expected_for_this_center
            best_center_vote = center_vote

    # Best result        
    print("Best candidate center:", best_center)
    print("Best candidate radius:", best_radius)
    print("Center vote:", best_center_vote)
    print("Observed photons in best annulus:", best_observed)
    print("Expected background photons:", best_expected)
    print("Best Poisson significance:", best_significance)
    print("Best Poisson p-value:", best_p_value)

    return best_center, best_radius, best_significance, best_p_value, best_observed, best_expected, best_center_vote
