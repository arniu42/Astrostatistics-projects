"""Reusable circle-search and Astrostatistics functions.

Start with get_histogram (center votes), top_candidates (shortlist),
and refine_circle (local fit). The radial test is in poisson_test.py.
The other sections handle masked sky areas, angular support, real-data
catalog queries, simulation summaries and Bayesian parameter estimation.

Positions/radii: arcsec. Areas: square arcsec. Center votes are not photon
counts. Search settings are chosen in the notebooks, not hidden here.
"""

import numpy as np
import csv
import os
import io
import time
import json
import hashlib
from concurrent.futures import as_completed, wait, FIRST_COMPLETED
from functools import lru_cache
from contextlib import redirect_stdout, redirect_stderr
from scipy.optimize import least_squares
from scipy.special import ndtr
from tqdm import tqdm
try:
    import loky
except ImportError:
    from joblib.externals import loky  # Same executor bundled with joblib.
from scipy.ndimage import gaussian_filter as smooth

#--------------------------------------------------------------------------------------------------------------

_active_executor = None  # Track only the pool created in the current process.


def worker_executor(num_workers):
    """Reuse CPU processes and avoid extra BLAS threads inside each worker.

    A worker is a process, not a promise of a particular physical CPU core.
    This works with loky on macOS, Windows and Linux. The operating system
    decides which cores run the workers.
    """
    # Some NumPy/SciPy libraries start their own threads. One thread per
    # library per worker avoids oversubscribing the available CPU cores.
    limits = {name: '1' for name in [
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}
    global _active_executor
    _active_executor = loky.get_reusable_executor(max_workers=num_workers, env=limits)
    return _active_executor


def close_workers():
    """Release idle processes and memory, without creating another pool."""
    global _active_executor
    if _active_executor is not None:
        _active_executor.shutdown(wait=True)
        _active_executor = None


def histogram_intersections(i, points, xedges, yedges):
    """Count the same bisector intersections as before, for base photon i.

    Use bounded-size blocks of chord pairs to reduce temporary array memory.
    The original meshgrid used the higher index as chord 1 and the lower
    index as chord 2; keep that order and the original intersection equations.
    No triples are randomly sampled or skipped.
    """
    base_point = points[i]
    other_points = points[i+1:]
    count = np.zeros((len(xedges)-1, len(yedges)-1))
    m = len(other_points)
    if m < 2:
        return count
    midpoints = (other_points + base_point)*0.5
    midperp_dirs = (other_points-base_point)[:, ::-1]*np.array([1, -1])
    # Bound the largest temporary array by processing groups of triangle rows.
    # For small datasets the whole triangle is handled in a single block.
    block_rows = max(1, min(m, 250000//m))
    for first in range(0, m-1, block_rows):
        last = min(m-1, first+block_rows)
        # Each row/column pair with column > row identifies one photon triple.
        r, c = np.nonzero(np.arange(first,last)[:,None] < np.arange(m)[None,:])
        r += first
        mid1, mid2 = midpoints[c], midpoints[r]
        dir1, dir2 = midperp_dirs[c], midperp_dirs[r]
        # Solve the two line equations for their intersection coordinates.
        # errstate suppresses division warnings; the finite-value filter follows.
        with np.errstate(divide="ignore", invalid="ignore"):
            cross_x = np.divide(
                (
                    -dir1[:, 1] * dir2[:, 0] * mid1[:, 0]
                    + dir1[:, 0]
                    * (dir2[:, 1] * mid2[:, 0] + dir2[:, 0] * (mid1[:, 1] - mid2[:, 1]))
                ),
                (-dir1[:, 1] * dir2[:, 0] + dir1[:, 0] * dir2[:, 1]),
            )
            cross_y = np.divide(
                -dir1[:, 0] * dir2[:, 1] * mid1[:, 1]
                + dir1[:, 1]
                * (dir2[:, 1] * (mid1[:, 0] - mid2[:, 0]) + dir2[:, 0] * mid2[:, 1]),
                (dir1[:, 1] * dir2[:, 0] - dir1[:, 0] * dir2[:, 1]),
            )

        # Parallel/degenerate chords give nonfinite intersections. The
        # histogram also excludes finite centers outside the search region.
        valid = np.isfinite(cross_x) & np.isfinite(cross_y)
        partial, _, _ = np.histogram2d(cross_x[valid], cross_y[valid],
                                       bins=[xedges,yedges])
        count += partial
    return count


def histogram_batch(points, xedges, yedges, first, last):
    """Accumulate several base photons in one worker, returning one map."""
    count = np.zeros((len(xedges)-1, len(yedges)-1))
    for i in range(first,last):
        count += histogram_intersections(i, points, xedges, yedges)
    return count


def histogram_batches(n, num_cpus):
    """Split base indices into batches of roughly equal triple counts.

    Early base photons have many more pairs than late base photons. Balance
    the number of triples, rather than the number of base photons.
    """
    remaining = np.arange(n-1,1,-1,dtype=np.int64)
    work = remaining*(remaining-1)//2
    cumulative = np.concatenate(([0],np.cumsum(work)))
    n_batches = min(n-2,max(4,4*num_cpus))
    targets = np.linspace(0,cumulative[-1],n_batches+1)
    edges = np.unique(np.searchsorted(cumulative,targets,side='left'))
    return [(int(first),int(last)) for first,last in zip(edges[:-1],edges[1:])]


# Intersections of bisectors from photon triples vote for possible circle centers.
def get_histogram(points, max_grid_error, background_scale, num_cpus, center_padding, *, show_progress=True):
    """Build a map of possible circle centers from triples of photon positions.

    Idea: three non-collinear points define a circle. If many photons belong to
    one ring, many of their triples vote near its center. Background triples
    also vote, so the map alone is not a detection.

    Search inputs
    -----------------
    max_grid_error : positive arcseconds
        Maximum distance from a point INSIDE a grid cell to its midpoint.
        Current notebooks: 100. For broad rings, compare 50, 100, and 200 as
        sensitivity experiments. A 20-arcsec-wide ring can require a much finer
        target (e.g. 5-10 arcsec) to avoid smearing it by a displaced center.
        This bound applies to the complete grid, not the surviving shortlist,
        and is not an uncertainty on a detected center.
    background_scale : positive arcseconds
        Gaussian standard deviation used to smooth the VOTE map before
        subtraction. Current: 95. Explore roughly 0.5-3 cell widths when studying
        sensitivity; there is no universal optimum. This does not estimate
        photon background. A scale far below one cell subtracts almost the
        same map and leaves very little residual signal.
    num_cpus : positive integer
        Worker processes. Choose 1 up to the available CPU count, subject to RAM;
        1-4 is a cautious starting experiment on a small machine, 8 is current.
        Batches reduce task overhead and temporary memory. More workers still need more RAM.
        show_progress: display completed voting batches (default True).
    center_padding : nonnegative arcseconds
        Extend the possible-center region this far beyond the photon bounds on
        EACH side. Current: 2000. Select padding according to the off-field centers allowed;
        0 through a trial maximum radius is a useful range to investigate.
        This adds center locations, not photons or observed sky area.

    Steps and outputs
    -----------------
    1. Choose grid edges from the photon bounds, padding, and grid-error target.
    2. For each triple, intersect two perpendicular chord bisectors.
    3. Count finite intersections inside the grid; sum the workers' vote maps.
    4. Smooth the raw map and subtract it to emphasize local peaks.
    Return xedges, yedges, histogram, counts, n_bins.
    Maps use [x_bin, y_bin]; transpose only for plotting.

    Cost: N*(N-1)*(N-2)/6 triples. Doubling photon count gives about eight times
    as many triples. Smaller grid cells increase map memory; changing grid
    resolution or the later shortlist does not reduce the number of triples.
    """
    # Require a numeric (N, 2) array and valid grid settings before the expensive step.
    if not isinstance(num_cpus, (int, np.integer)) or isinstance(num_cpus, (bool,np.bool_)) or num_cpus < 1:
        raise ValueError("num_cpus must be a positive integer.")
    points = np.asarray(points, dtype=float)

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 3
        or not np.isfinite(points).all()
    ):
        raise ValueError("points must contain at least 3 finite [x, y] rows.")

    if not np.isfinite(center_padding) or center_padding < 0:
        raise ValueError("center_padding must be finite and nonnegative.")

    if not np.isfinite(max_grid_error) or max_grid_error <= 0:
        raise ValueError("max_grid_error must be finite and positive.")

    if not np.isfinite(background_scale) or background_scale <= 0:
        raise ValueError("background_scale must be finite and positive.")

    
    # Extend the photon bounds to allow centers outside the observed field.
    # Padding is added on both sides of each axis; it is not observed area.
    search_width_x = np.ptp(points[:, 0]) + 2 * center_padding
    search_width_y = np.ptp(points[:, 1]) + 2 * center_padding

    if search_width_x <= 0 or search_width_y <= 0:
        raise ValueError("The center-search region must have positive width and height.")


    # Derive the number of bins from the grid-error target
    # Round up so half the cell diagonal does not exceed max_grid_error.
    # n_bins is CALCULATED: do not tune it separately from max_grid_error.
    # A rectangular field can have different x/y cell widths despite using
    # the same number of bins on each axis.
    n_bins = max(2, int(np.ceil(np.hypot(search_width_x, search_width_y)/ (2 * max_grid_error))))

    print("Calculated bins per axis:", n_bins)
    print("Total histogram cells:", n_bins * n_bins)


    # Original photon coordinate range
    x_min_data, x_max_data = points[:, 0].min(), points[:, 0].max()
    y_min_data, y_max_data = points[:, 1].min(), points[:, 1].max()

    # Expand the search region for possible circle centers
    # This is important when the observed circle is cut off by the image border
    x_min = x_min_data - center_padding
    x_max = x_max_data + center_padding
    y_min = y_min_data - center_padding
    y_max = y_max_data + center_padding

    # n_bins cells need n_bins + 1 boundaries on each axis.
    xedges = np.linspace(x_min, x_max, n_bins + 1)
    yedges = np.linspace(y_min, y_max, n_bins + 1)

    # Each batch returns one partial map instead of a map for every photon.
    # When num_cpus=1, run directly: do NOT create a nested process pool.
    batches = histogram_batches(len(points), num_cpus)
    histogram = np.zeros((n_bins,n_bins))
    if num_cpus == 1:
        for first,last in tqdm(batches, desc='Voting batches', disable=not show_progress):
            histogram += histogram_batch(points,xedges,yedges,first,last)
    else:
        executor = worker_executor(min(num_cpus,len(batches)))
        jobs = [executor.submit(histogram_batch,points,xedges,yedges,first,last)
                for first,last in batches]
        try:
            for job in tqdm(as_completed(jobs), total=len(jobs),
                            desc='Voting batches', disable=not show_progress):
                histogram += job.result()
        except BaseException:
            # Stop workers on errors or a notebook interrupt, then propagate it.
            executor.shutdown(wait=False, kill_workers=True)
            raise
    # Every histogram entry is an integer count held in a float64 array.
    # Summing batches in completion order therefore preserves exact votes
    # for the dataset sizes considered here.

    dx = float(np.mean(np.diff(xedges)))
    dy = float(np.mean(np.diff(yedges)))

    actual_grid_error = 0.5 * np.hypot(dx, dy)
    print(" ")
    print("Cell width in x:", dx)
    print("Cell width in y:", dy)
    print("Maximum midpoint error within a cell:", actual_grid_error)

    # Convert physical smoothing scale to array-cell units
    # The histogram has the native NumPy convention: histogram[x_bin, y_bin].
    # SciPy allows a different sigma for each array axis.

    sigma_x = background_scale / dx
    sigma_y = background_scale / dy

    background_histogram = smooth(histogram, sigma=(sigma_x, sigma_y))

    # This difference is a filtered voting score, not a photon-count image.
    counts = histogram - background_histogram

    print("Gaussian sigma in cells:", sigma_x, sigma_y)

    return (xedges, yedges, histogram, counts, n_bins)

#--------------------------------------------------------------------------------------------------------------
def top_candidates(counts, xedges, yedges, number_of_candidates, *, peak_window=1):
    """Turn the voting map into a limited list of possible [x, y] centers.

    number_of_candidates : positive integer
        Maximum centers to return, not a detection threshold. Both notebooks
        currently use n_bins, so their budget DOES depend on grid resolution.
        Around 100-300 is an exploratory budget for these examples; no fixed
        budget guarantees that the correct center survives. Increasing it adds
        radial-test work without rebuilding the vote map.
    peak_window : positive ODD integer, in grid cells
        1: sort all cells, with no local-peak requirement (generated notebook).
        5: keep positive maxima in 5-by-5 neighborhoods (real notebook).
        3, 5, and 7 are useful sensitivity comparisons. Larger windows suppress
        more neighboring centers, but can also merge nearby genuine peaks.
        The window has a different angular size when grid resolution changes.

    Steps: sort by decreasing filtered vote; optionally keep local maxima;
    remove nearby equal-height duplicates; stop at the budget; convert chosen
    cells to their midpoint coordinates. It may return fewer than the budget.
    Return centers and corresponding filtered votes in matching order.
    Neither input nor output is an array of detected ring photon counts.
    """
    from scipy.ndimage import maximum_filter

    counts = np.asarray(counts, dtype=float)
    xedges, yedges = np.asarray(xedges), np.asarray(yedges)
    if (counts.ndim != 2 or not np.isfinite(counts).all()
            or xedges.shape != (counts.shape[0] + 1,)
            or yedges.shape != (counts.shape[1] + 1,)):
        raise ValueError("Supply a finite 2D vote map and matching grid edges.")
    for name, value in [("number_of_candidates", number_of_candidates),
                        ("peak_window", peak_window)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if peak_window % 2 == 0:
        raise ValueError("peak_window must be odd: 1, 3, 5, ...")

    # Sort exactly as before. With peak_window=1, selection is unchanged.
    order = np.argsort(counts.ravel())[::-1]
    if peak_window > 1:
        neighborhood_max = maximum_filter(
            counts, size=peak_window, mode="constant", cval=-np.inf
        )
        is_peak = (counts == neighborhood_max) & (counts > 0)
        order = order[is_peak.ravel()[order]]

    chosen_bins = []
    half_window = peak_window // 2
    for flat_index in order:
        i, j = np.unravel_index(flat_index, counts.shape)
        # Equal-height plateaus can contain adjacent maxima. Keep one nearby
        # representative instead of letting tied neighbors fill the shortlist.
        if peak_window > 1 and any(
            abs(i - old_i) <= half_window and abs(j - old_j) <= half_window
            for old_i, old_j in chosen_bins
        ):
            continue
        chosen_bins.append((i, j))
        if len(chosen_bins) == number_of_candidates:
            break

    top_candidate_centers = []
    top_candidate_votes = []
    for i, j in chosen_bins:
        top_candidate_centers.append(np.array([
            0.5 * (xedges[i] + xedges[i + 1]),
            0.5 * (yedges[j] + yedges[j + 1]),
        ]))
        top_candidate_votes.append(counts[i, j])

    print("Candidate centers retained:", len(chosen_bins))
    for rank, center in enumerate(top_candidate_centers, start=1):
        print(rank, ":", center)
    return top_candidate_centers, top_candidate_votes


#--------------------------------------------------------------------------------------------------------------
# Uniform-background model on a field with source-mask holes.
def make_masked_uniform_background(points, area_points, area_per_point):
    """Create a function that can measure an annulus's usable area.

    The real notebook and optional real-data study pass its .effective_area
    attribute to the active local test. The helper also calculates one global
    photon density, but the active local test does not use that density.

    Inputs (calculated upstream, not tuning controls)
    ------------------------------------------------
    points : nonempty (N, 2) retained photon positions, in arcsec.
    area_points : nonempty (M, 2) artificial positions, in the same coordinates.
        Start with positions uniformly sampling sky area, then remove the SAME
        source holes used for photons. These points measure area, not brightness.
    area_per_point : positive square arcseconds
        Original sampled field area / ORIGINAL number of area samples.
        Do not recompute it after masking: removed samples represent lost area.

    How it works
    ------------
    usable_area = retained samples * area_per_point.
    density = retained photons / usable_area.
    effective_area counts retained samples inside each requested annulus and
    multiplies by area_per_point. The returned background_model would multiply
    that area by density if called directly (the old global-background path).
    Functions can have named attributes in Python, so we attach effective_area
    and diagnostics to background_model before returning it.

    The real notebook samples uniform RA and sin(DEC), representing sky solid
    angle in square arcseconds. It clips to the supplied rectangle and holes;
    it has no exposure map. Increase the number of area samples to check area
    stability, especially for thin annuli and narrow angular sectors.
    """
    points = np.asarray(points, dtype=float)
    area_points = np.asarray(area_points, dtype=float)
    for name, array in (("points", points), ("area_points", area_points)):
        if (array.ndim != 2 or array.shape[1] != 2 or len(array) == 0
                or not np.isfinite(array).all()):
            raise ValueError(f"{name} must be a nonempty finite (N, 2) array.")
    if not np.isfinite(area_per_point) or area_per_point <= 0:
        raise ValueError("area_per_point must be positive and finite.")
    area_points = area_points.copy()
    usable_area = float(len(area_points) * area_per_point)
    density = float(len(points) / usable_area)
    cached_center = None
    cached_radii = None

    def effective_area(center, inner_radii, outer_radii):
        """Return usable area for each [inner_radius, outer_radius) interval.

        center is one [x, y] pair; radii are matching 1D arcsec arrays with
        0 <= inner < outer. Distances are sorted once per center and cached
        for reuse at its other trial radii/widths. Areas are in arcsec squared.
        """
        nonlocal cached_center, cached_radii
        center = np.asarray(center, dtype=float)
        inner = np.asarray(inner_radii, dtype=float)
        outer = np.asarray(outer_radii, dtype=float)
        if (center.shape != (2,) or not np.isfinite(center).all()
                or inner.ndim != 1 or outer.shape != inner.shape
                or not np.isfinite(inner).all() or not np.isfinite(outer).all()
                or np.any(inner < 0) or np.any(outer <= inner)):
            raise ValueError("Require a finite center and matching 0 <= inner < outer arrays.")
        # poisson_test visits several widths per center. Sort the area-sample
        # distances once per center and reuse them for each of those widths.
        if cached_center is None or not np.array_equal(center, cached_center):
            cached_radii = np.sort(np.linalg.norm(area_points - center, axis=1))
            cached_center = center.copy()
        sample_counts = (np.searchsorted(cached_radii, outer, side="left")
                         - np.searchsorted(cached_radii, inner, side="left"))
        return sample_counts * float(area_per_point)

    def background_model(center, inner_radii, outer_radii):
        """Return global density times usable area (expected photon counts).

        The current local test uses .effective_area instead of calling this.
        """
        return density * effective_area(center, inner_radii, outer_radii)

    # Expose the numerical areas for inspection without changing poisson_test's API.
    background_model.effective_area = effective_area
    background_model.usable_area = usable_area
    background_model.background_density = density
    background_model.area_per_point = float(area_per_point)
    background_model.sample_count = len(area_points)
    return background_model

#--------------------------------------------------------------------------------------------------------------

def calculate_event_time(
    radius_arcsec,
    dust_distance_kpc,
    observation_time_s,
    *,
    source_distance_kpc=None,
    time_reference=None,
):
    """Infer the direct X-ray flash arrival epoch from one fitted echo ring.

    Inputs are scalar numbers: angular radius in arcsec, observer-to-dust
    distance in kpc, and observation time in seconds since a chosen reference.
    Use the epoch associated with the fitted radius, not an arbitrary photon.

    source_distance_kpc=None uses a distant source with Galactic dust. A finite
    source distance uses Euclidean, noncosmological geometry. Both branches
    assume small angles, a short flash, and one thin dust layer. This is not a
    detection test, an uncertainty calculation, or a multi-epoch expansion fit.

    time_reference may be a scalar astropy.time.Time marking zero seconds.
    Without it, event_time_s is relative to the same reference as observation_time_s.
    A negative event_time_s is valid. The epoch is the arrival time of the direct
    X-ray flash, not necessarily the GW arrival or the source's emission date.

    Returns a dictionary. Numeric keys include units in their names; event_time
    and observation_time are optional Astropy Time objects, otherwise None.

    Input ranges and interpretation
    -------------------------------
    radius_arcsec > 0: use the fitted radius; do not tune it in this helper.
    dust_distance_kpc > 0: an independently assumed/measured distance; there is
        no universal appropriate range. It changes the inferred date directly.
    source_distance_kpc: None for the distant-source approximation, or a finite
        number strictly larger than the dust distance for a Galactic source.
    observation_time_s: any finite number relative to the chosen reference,
        including zero or a negative time. It is not an exposure duration.
    time_reference: None or one Astropy Time object; only needed for a date.
    Pass plain numbers in the named units, not Astropy quantities like 2*u.kpc.

    Steps: validate units and distances; convert arcsec to radians; calculate
    d_eff = d or d/(1-d/D); delay = d_eff*theta**2/(2*c); subtract the delay from
    the observation epoch; optionally convert seconds into a calendar date.
    The constants below are fixed unit conversions, not parameters to adjust.
    """
    # Require explicit numeric units, avoiding accidental arcmin/arcsec mixing.
    def scalar(value, name):
        """Convert one unitless numeric input to a finite float; reject unit objects.
        """
        if hasattr(value, "unit"):
            raise TypeError(f"{name} must be a plain number in the stated units.")
        if np.ndim(value) != 0 or isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be one finite number.")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be one finite number.") from exc
        if not np.isfinite(value):
            raise ValueError(f"{name} must be one finite number.")
        return value

    radius_arcsec = scalar(radius_arcsec, "radius_arcsec")
    dust_distance_kpc = scalar(dust_distance_kpc, "dust_distance_kpc")
    observation_time_s = scalar(observation_time_s, "observation_time_s")
    if radius_arcsec <= 0 or dust_distance_kpc <= 0:
        raise ValueError("Radius and observer-to-dust distance must be positive.")

    # Same constants and geometry as the dataset generator.
    speed_of_light_m_s = 299792458.0
    meters_per_kpc = 3.085677581491367e19
    seconds_per_day = 86400.0
    theta_rad = np.deg2rad(radius_arcsec / 3600.0)

    effective_distance_kpc = dust_distance_kpc
    if source_distance_kpc is not None:
        source_distance_kpc = scalar(source_distance_kpc, "source_distance_kpc")
        if source_distance_kpc <= dust_distance_kpc:
            raise ValueError("The source must be farther away than the dust.")
        # Do not supply a cosmological luminosity distance here.
        effective_distance_kpc /= (1.0 - dust_distance_kpc / source_distance_kpc)

    # Delay = d_eff * theta^2 / (2*c); flash epoch = observation epoch - delay.
    delay_s = float(
        effective_distance_kpc * meters_per_kpc * theta_rad**2
        / (2.0 * speed_of_light_m_s)
    )
    event_time_s = observation_time_s - delay_s
    if not np.isfinite([delay_s, event_time_s]).all() or delay_s <= 0:
        raise ValueError("Inputs produce an invalid or unrepresentable delay.")
    delay_days = delay_s / seconds_per_day

    result = {
        "radius_arcsec": radius_arcsec,
        "radius_arcmin": radius_arcsec / 60.0,
        "radius_rad": float(theta_rad),
        "dust_distance_kpc": dust_distance_kpc,
        "source_distance_kpc": source_distance_kpc,
        "effective_distance_kpc": effective_distance_kpc,
        "observation_time_s": observation_time_s,
        "delay_s": delay_s,
        "delay_days": delay_days,
        "event_time_s": event_time_s,
        "event_time_days": event_time_s / seconds_per_day,
        # Transverse scattering radius at the dust plane, NOT the source's size.
        "dust_ring_radius_pc": float(dust_distance_kpc * 1000.0 * theta_rad),
        # Model prediction from theta proportional to sqrt(t - t0).
        # The static generator does not simulate this expansion.
        "expansion_rate_arcsec_per_day": radius_arcsec / (2.0 * delay_days),
        "observation_time": None,
        "event_time": None,
    }

    # Calendar conversion is optional; do not assume a date or a FITS epoch.
    if time_reference is not None:
        from astropy.time import Time, TimeDelta

        if not isinstance(time_reference, Time) or not time_reference.isscalar:
            raise TypeError("time_reference must be one astropy.time.Time object.")
        if bool(time_reference.mask) or not np.isfinite(time_reference.jd):
            raise ValueError("time_reference must be a finite, unmasked date.")
        result["observation_time"] = time_reference + TimeDelta(
            observation_time_s, format="sec"
        )
        result["event_time"] = result["observation_time"] - TimeDelta(
            delay_s, format="sec"
        )

    return result

#--------------------------------------------------------------------------------------------------------------

def annular_sector_profile(points, candidate, area_points, area_per_point,
                           n_sectors=8, min_area_samples=32):
    """Make the gallery's orange/blue counts for slices around one ring.

    Used by the real notebook. candidate is one dictionary returned by the
    active local test, including the ring and both background-annulus bounds.
    points are photons; area_points and area_per_point describe the same masks.

    n_sectors : integer >= 2
        Equal angular slices. Current: 8 (45 degrees each). Exploring 4-12
        trades angular detail against fewer photons/area samples per slice.
        Keep consistent with the angular-ranking setting; the notebook's
        plot label currently assumes eight slices.
    min_area_samples : positive integer
        Minimum artificial samples in EACH of ring/inner/outer region, PER
        sector. Current: 32; 32-128 is a useful numerical sensitivity check,
        not a photon threshold. Prefer increasing area samples if too sparse.

    Steps: measure radius/angle; count photons and area samples in each sector;
    scale the two background counts to the ring's area; subtract expected from
    observed. Sector 1 starts at -180 degrees in the local x/y plane.
    The returned dictionary contains observed, expected, excess, validity flags,
    and summary measures. top_two_excess_fraction is the share of POSITIVE excess
    in the two strongest sectors. NaN means it cannot be reliably calculated.

    These fixed-boundary bars are for inspection. The automatic ranking below
    repeats its calculation over rotated boundaries and uses a different score.
    """
    points = np.asarray(points, dtype=float)
    area_points = np.asarray(area_points, dtype=float)
    for name, array in [("points", points), ("area_points", area_points)]:
        if (array.ndim != 2 or array.shape[1] != 2 or len(array) == 0
                or not np.isfinite(array).all()):
            raise ValueError(f"{name} must be a finite nonempty (N, 2) array.")
    for name, value in [("n_sectors", n_sectors), ("min_area_samples", min_area_samples)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if n_sectors < 2 or not np.isfinite(area_per_point) or area_per_point <= 0:
        raise ValueError("Require at least two sectors and positive area_per_point.")
    center = np.asarray(candidate["center"], dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("candidate must contain a finite center.")

    # Measure radius and angle once for photons and independent area samples.
    offsets = points - center
    area_offsets = area_points - center
    radii = np.linalg.norm(offsets, axis=1)
    area_radii = np.linalg.norm(area_offsets, axis=1)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    area_angles = np.arctan2(area_offsets[:, 1], area_offsets[:, 0])
    angle_edges = np.linspace(-np.pi, np.pi, n_sectors + 1)

    # Order: trial ring, inner background annulus, outer background annulus.
    bounds = [(candidate["inner_radius"], candidate["outer_radius"]),
              candidate["inner_control_bounds"], candidate["outer_control_bounds"]]
    photon_counts, sample_counts = [], []
    for inner, outer in bounds:
        if not np.isfinite([inner, outer]).all() or not 0 <= inner < outer:
            raise ValueError("Require finite 0 <= inner < outer boundaries.")
        photon_counts.append(np.histogram(
            angles[(radii >= inner) & (radii < outer)], angle_edges)[0])
        sample_counts.append(np.histogram(
            area_angles[(area_radii >= inner) & (area_radii < outer)], angle_edges)[0])
    photon_counts = np.asarray(photon_counts)
    sample_counts = np.asarray(sample_counts)
    areas = sample_counts * area_per_point

    # Use only sectors with adequately sampled areas in ALL three regions.
    valid = np.all(sample_counts >= min_area_samples, axis=0)
    expected = np.full(n_sectors, np.nan)
    expected[valid] = ((photon_counts[1, valid] + photon_counts[2, valid])
                       * areas[0, valid] / (areas[1, valid] + areas[2, valid]))
    observed = photon_counts[0]
    excess = observed - expected
    positive = np.maximum(excess, 0.0)

    # A large fraction means much of the excess is concentrated in two sectors.
    # Do not report this fraction if some sectors cannot be measured reliably.
    concentration = np.nan
    if valid.all() and positive.sum() > 0:
        concentration = float(np.sort(positive)[-2:].sum() / positive.sum())
    return {
        "observed": observed, "expected": expected, "excess": excess,
        "valid": valid, "valid_sectors": int(valid.sum()),
        "positive_sectors": int(np.sum(valid & (excess > 1e-12))),
        "top_two_excess_fraction": concentration,
        "angle_edges": angle_edges,
    }

#--------------------------------------------------------------------------------------------------------------

def rank_candidates_by_angular_support(
    points, candidates, area_points, area_per_point, *,
    n_sectors=8, required_sectors=None, n_rotations=180, min_area_samples=32,
):
    """Order an existing candidate list by evidence spread around each circle.

    Used by the real notebook and simulation study. No centers, radii, or widths are searched
    here: only the records that survived the radial shortlist are compared.

    Settings
    --------
    n_sectors : integer >= 2; current 8 (45 degrees per slice).
        Roughly 4-12 is an exploratory range: more slices need more photons.
    required_sectors : integer 1..n_sectors, or None for a strict majority.
        Current 5 of 8. A majority through all sectors is useful to investigate
        for broad rings; requiring fewer favors shorter arcs and localized
        structure. This is a statistical combination, not just a count of bars
        with observed > expected. No setting is calibrated as a detection cut.
    n_rotations : positive integer; current 180.
        Try 90, 180, and 360 to check stability. At eight sectors, 180 offsets
        cover 0..45 degrees in 0.25-degree steps, excluding the endpoint.
        More offsets cost time and can lower the score by finding a weaker
        partition; a finite grid does not guarantee exact rotation invariance.
    min_area_samples : positive integer; current 32 per region per sector.
        Compare 32-128 together with denser area sampling if necessary.
    area_per_point : positive, CALCULATED area weight. Equal weights cancel
        in the ratios, but area_points must still sample the correct usable sky.

    Steps
    -----
    1. Count photons and artificial area samples in the same ring/control
       sectors for every rotation. Invalid/undersampled sectors get p = 1.
    2. For each sector, compare ring versus controls using a binomial tail.
    3. Sort sector probabilities. With 5 required out of 8, combine them as
       min(1, 4 * fifth_smallest_p). A few tiny probabilities alone cannot win.
    4. Keep the largest combined probability (weakest evidence) over rotations.
    5. angular_score = -log10(that value). Higher is preferred; the radial
       log(p) breaks angular-score ties. A zero score gives no angular support
       under this rule; it does not prove that the ring is absent.

    Return COPIES of candidate dictionaries, in angular-score order, adding
    angular_score and diagnostics. radial_rank preserves each record's original
    1-based radial position for gallery labels. The notebook, not this function,
    decides whether a zero leading score should stop automatic selection.

    This score is not a confidence percentage, Gaussian sigma, or calibrated
    full-search p-value. Faint/partial rings can rank poorly, and the best radius
    at a center may already have been discarded by the earlier radial stage.
    """
    from scipy.stats import binom
    from scipy.special import logsumexp

    points = np.asarray(points, dtype=float)
    area_points = np.asarray(area_points, dtype=float)
    for name, array in [("points", points), ("area_points", area_points)]:
        if (array.ndim != 2 or array.shape[1] != 2 or len(array) == 0
                or not np.isfinite(array).all()):
            raise ValueError(f"{name} must be a finite nonempty (N, 2) array.")
    for name, value in [("n_sectors", n_sectors), ("n_rotations", n_rotations),
                        ("min_area_samples", min_area_samples)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if n_sectors < 2 or not np.isfinite(area_per_point) or area_per_point <= 0:
        raise ValueError("Require at least two sectors and positive area_per_point.")
    if required_sectors is None:
        required_sectors = n_sectors // 2 + 1  # A strict majority, not all sectors.
    if (isinstance(required_sectors, (bool, np.bool_))
            or not isinstance(required_sectors, (int, np.integer))
            or not 1 <= required_sectors <= n_sectors):
        raise ValueError("required_sectors must be an integer from 1 to n_sectors.")

    # Angles below are in RADIANS; output rotation diagnostics use degrees.
    # At 8 sectors and 180 rotations, move boundaries by 0.25 degrees each time.
    # One sector's width covers every distinct rotation of the partition.
    sector_width = 2 * np.pi / n_sectors
    starts = np.arange(n_rotations) * sector_width / n_rotations
    edges = starts[:, None] + np.arange(n_sectors + 1) * sector_width

    def count_regions(coordinates, center, bounds):
        """Count points in each region, rotation, and angular slice.

        Use the same code for real photons and artificial area positions.
        Duplicate sorted angles after 2*pi so sectors crossing zero wrap correctly.
        Return shape (3 regions, n_rotations, n_sectors).
        """
        offsets = coordinates - center
        radii = np.linalg.norm(offsets, axis=1)
        angles = np.mod(np.arctan2(offsets[:, 1], offsets[:, 0]), 2 * np.pi)
        counts = []
        for inner, outer in bounds:
            in_annulus = (radii >= inner) & (radii < outer)
            ordered = np.sort(angles[in_annulus])
            # Duplicate angles after 360 degrees so wrapping sectors work too.
            ordered = np.concatenate((ordered, ordered + 2 * np.pi))
            counts.append(np.diff(np.searchsorted(ordered, edges, side="left"), axis=1))
        return np.asarray(counts)  # region, rotation, sector

    ranked = []
    for original_rank, candidate in enumerate(candidates, start=1):
        center = np.asarray(candidate["center"], dtype=float)
        bounds = np.asarray([
            (candidate["inner_radius"], candidate["outer_radius"]),
            candidate["inner_control_bounds"], candidate["outer_control_bounds"],
        ], dtype=float)
        if (center.shape != (2,) or not np.isfinite(center).all()
                or bounds.shape != (3, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] < 0) or np.any(bounds[:, 0] >= bounds[:, 1])):
            raise ValueError("Supply a finite center and valid annular boundaries.")

        # Count photons AND usable area in the same sectors and masked regions.
        counts = count_regions(points, center, bounds)
        samples = count_regions(area_points, center, bounds)
        valid = np.all(samples >= min_area_samples, axis=0)
        total = counts.sum(axis=0)
        area_fraction = np.zeros_like(total, dtype=float)
        # Each area sample has the SAME weight, so area_per_point cancels here.
        area_fraction[valid] = samples[0, valid] / samples[:, valid].sum(axis=0)

        # Same conditional on/off comparison as the local Poisson function,
        # now performed separately in each angular sector. log(p)=0 means
        # p=1: a missing/undersampled sector supplies no supporting evidence.
        log_p = np.zeros_like(total, dtype=float)
        log_p[valid] = binom.logsf(counts[0, valid] - 1, total[valid], area_fraction[valid])
        # Preserve extremely small probabilities instead of rounding to zero.
        tail_cache = {}
        for rotation, sector in np.argwhere(valid & np.isneginf(log_p)):
            k = int(counts[0, rotation, sector])
            n = int(total[rotation, sector])
            q = float(area_fraction[rotation, sector])
            key = (k, n, q)
            if key not in tail_cache:
                tail_cache[key] = logsumexp(binom.logpmf(np.arange(k, n + 1), n, q))
            log_p[rotation, sector] = tail_cache[key]

        # For 5 of 8 sectors, use the FIFTH smallest p, multiplied by 4.
        # Thus one or two extremely bright patches cannot dominate the score.
        # This is the Bonferroni partial-conjunction construction, used here
        # only for ranking data-selected rings, not as a full-search p-value.
        # Reference: Benjamini & Heller (2008), doi:10.1111/j.1541-0420.2007.00984.x
        ordered_log_p = np.sort(log_p, axis=1)
        combined_log_p = np.minimum(
            0.0, ordered_log_p[:, required_sectors - 1]
            + np.log(n_sectors - required_sectors + 1),
        )
        # Use the WEAKEST rotation, so a lucky boundary placement cannot win.
        worst_rotation = int(np.argmax(combined_log_p))
        angular_score = max(0.0, float(-combined_log_p[worst_rotation] / np.log(10)))
        row = dict(candidate)
        row.update(
            radial_rank=original_rank,
            angular_score=angular_score,
            angular_required_sectors=int(required_sectors),
            angular_min_valid_sectors=int(valid.sum(axis=1).min()),
            angular_worst_rotation_deg=float(np.rad2deg(starts[worst_rotation])),
        )
        ranked.append(row)

    # The existing radial score breaks angular ties. It is not added to the
    # angular score, so we need no arbitrary weight between the two measures.
    return sorted(ranked, key=lambda row: (
        -row["angular_score"], row["log_p_value"], tuple(row["center"]),
        row["radius"], row["width"],
    ))


# -----------------------------------------------------------------------------
# Local geometric refinement (used by all three notebooks)
# -----------------------------------------------------------------------------
def radial_residuals(change, fit_points, coarse_center, coarse_radius):
    """Signed radial distance from each photon to a trial circumference.

    change = [change in x, change in y, change in radius], in arcsec.
    Positive residuals are outside the circle; negative are inside.
    """
    trial_center = coarse_center + change[:2]
    trial_radius = coarse_radius + change[2]
    return np.linalg.norm(fit_points - trial_center, axis=1) - trial_radius


def refine_circle(points, center, radius, xedges, yedges, dr):
    """Refine a coarse circle with the original bounded robust least-squares fit.

    Keep a fixed belt of photons within one grid diagonal of the coarse
    circumference. Fit x, y and radius together. The center may move by one
    cell per axis and the radius by one diagonal. This is a local fit, not
    a detection test or an uncertainty estimate. The known truth is not used.

    Return a dictionary with the refined center/radius, belt mask (aligned
    with the input photon rows), fit points and a warning flag near bounds.
    Raise ValueError for invalid inputs or too few/non-collinear points;
    raise RuntimeError if the numerical optimizer fails.
    """
    if center is None or radius is None:
        raise ValueError("Calculate an initial center and radius first.")
    coarse_center = np.asarray(center, dtype=float).copy()
    coarse_radius = float(radius)
    fit_data = np.asarray(points, dtype=float)
    if (fit_data.ndim != 2 or fit_data.shape[1] != 2 or not np.isfinite(fit_data).all()):
        raise ValueError("points must contain finite (x, y) coordinates.")
    if (coarse_center.shape != (2,) or not np.isfinite(coarse_center).all()
            or not np.isfinite(coarse_radius) or coarse_radius <= 0):
        raise ValueError("The starting center/radius is invalid.")

    # Grid-cell side lengths determine the belt and local search limits.
    dx = float(np.median(np.diff(xedges)))
    dy = float(np.median(np.diff(yedges)))
    if not np.isfinite([dx, dy, dr]).all() or min(dx, dy, dr) <= 0:
        raise ValueError("Grid spacings and dr must be positive and finite.")
    diagonal = np.hypot(dx, dy)

    # Keep the same photon subset for every optimizer step.
    initial_distances = np.linalg.norm(fit_data - coarse_center, axis=1)
    fit_mask = np.abs(initial_distances - coarse_radius) <= diagonal
    fit_points = fit_data[fit_mask]
    if len(fit_points) < 10:
        raise ValueError("Too few photons in the fitting belt; inspect the candidate.")
    if np.linalg.matrix_rank(fit_points - fit_points.mean(axis=0)) < 2:
        raise ValueError("The fitting points are collinear.")

    # Start at zero change. Bounds keep the fit close to the coarse circle
    # and prevent a negative radius. They are not parameter error bars.
    lower = np.array([-dx, -dy, max(-diagonal, -0.99 * coarse_radius)])
    upper = np.array([dx, dy, diagonal])
    fit = least_squares(
        radial_residuals, x0=np.zeros(3),
        args=(fit_points, coarse_center, coarse_radius), bounds=(lower, upper),
        loss="soft_l1",  # Downweight photons far from the trial ring.
        f_scale=2.0 * dr, x_scale=upper, max_nfev=2000,
    )
    if not fit.success:
        raise RuntimeError(f"Refinement failed: {fit.message}")

    # Warn if the optimizer approaches its limits (within 1% of the interval).
    near_bound = bool(np.any(np.minimum(fit.x - lower, upper - fit.x) < 0.01 * (upper - lower)))
    return {"center": coarse_center + fit.x[:2], "radius": coarse_radius + fit.x[2],
            "fit_mask": fit_mask, "fit_points": fit_points, "fit_count": len(fit_points),
            "near_bound": near_bound}


# -----------------------------------------------------------------------------
# Reusable area-sampling and source-mask helpers
# -----------------------------------------------------------------------------
def sample_square_area(field_side, area_sample_power=20, seed=110):
    """Return artificial equal-area points and their area weight in arcsec^2.

    These Sobol points measure geometry; they are not photons. Their count
    is 2**area_sample_power. Use the same field and samples for calibration
    and testing. Exact radial square areas are calculated in poisson_test.py.
    """
    from scipy.stats import qmc
    if not np.isfinite(field_side) or field_side <= 0:
        raise ValueError("field_side must be positive.")
    samples = (qmc.Sobol(2, scramble=True, seed=seed).random_base2(area_sample_power)-0.5)*field_side
    return samples, field_side**2 / len(samples)


def source_exclusion_mask(source_coords, coordinates, exclusion_radius):
    """Return a mask keeping coordinates outside all source-exclusion disks.

    Also return matched coordinate indices and separations for diagnostics.
    Use the same exclusion radius for photons and artificial area samples.
    """
    from astropy.coordinates import search_around_sky
    import astropy.units as u
    keep = np.ones(len(coordinates), dtype=bool)
    if source_coords is None or len(source_coords) == 0:
        return keep, np.array([], dtype=int), np.array([])*u.arcsec
    _, indices, sep2d, _ = search_around_sky(source_coords, coordinates, exclusion_radius)
    keep[indices] = False
    return keep, indices, sep2d


def sample_sky_area(center_sky, ra_min, ra_max, dec_min, dec_max,
                    source_coords=None, exclusion_radius=None, *,
                    area_sample_power=20, seed=110):
    """Sample a non-wrapping RA/Dec rectangle, then remove source holes.

    RA is uniform and sin(Dec) is uniform, giving equal solid-angle weights.
    Transform retained samples to the same local arcsec frame as the photons.
    Return (area_points, area_per_point, original_sample_count). The weight
    uses the count BEFORE masking. No exposure map is modeled.
    """
    from scipy.stats import qmc
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if not 0 < ra_max - ra_min < 180:
        raise ValueError("This sampler needs a non-wrapping RA section narrower than 180 degrees.")
    sin_dec_min = np.sin(np.deg2rad(dec_min))
    sin_dec_max = np.sin(np.deg2rad(dec_max))
    if not sin_dec_max > sin_dec_min:
        raise ValueError("The sky section must have positive area.")
    sample_uv = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(area_sample_power)
    area_ra = ra_min + sample_uv[:, 0] * (ra_max - ra_min)
    area_dec = np.rad2deg(np.arcsin(sin_dec_min + sample_uv[:, 1] * (sin_dec_max - sin_dec_min)))
    area_coords = SkyCoord(ra=area_ra*u.deg, dec=area_dec*u.deg)
    keep, _, _ = source_exclusion_mask(source_coords, area_coords, exclusion_radius)
    area_dx, area_dy = center_sky.spherical_offsets_to(area_coords[keep])
    area_points = np.column_stack((area_dx.to_value(u.arcsec), area_dy.to_value(u.arcsec)))
    section_area = np.deg2rad(ra_max-ra_min)*(sin_dec_max-sin_dec_min)*(180/np.pi*3600)**2
    return area_points, section_area/len(sample_uv), len(sample_uv)


# -----------------------------------------------------------------------------
# Catalog-query utilities for the real-data notebook
# -----------------------------------------------------------------------------
class CatalogQueryTimeout(TimeoutError):
    """The catalog-query waiting limit has expired."""


def catalog_call_with_deadline(call, catalog_deadline):
    """Run one catalog request while limiting how long the notebook waits.

    Use the remaining shared deadline, not a fresh 60 seconds per call.
    Return the result or raise the error; a late worker cannot change masks.
    """
    from queue import Queue, Empty
    from threading import Thread

    remaining = catalog_deadline - time.monotonic()
    if remaining <= 0:
        raise CatalogQueryTimeout("Catalog-query time limit reached.")
    result = Queue(maxsize=1)

    def worker():
        """Put either the catalog result or its exception into this call's queue.
        """
        try:
            result.put((True, call()))
        except Exception as err:
            result.put((False, err))

    # A blocked network call cannot be cancelled here. Stop waiting at the
    # deadline; a late result stays in this private queue and changes no masks.
    Thread(target=worker, daemon=True).start()
    try:
        success, value = result.get(timeout=max(0.0, catalog_deadline - time.monotonic()))
    except Empty:
        raise CatalogQueryTimeout("Catalog-query time limit reached.") from None
    if not success:
        raise value
    return value


def query_heasarc_catalog(heasarc, catalog_name, center, radius, catalog_deadline):
    """
    Query one HEASARC catalog with an explicit client and shared deadline.

    Try columns='*' first. If that fails because of astroquery/HEASARC
    version differences, fall back to the default returned columns.
    """
    print()
    print("Querying catalog:", catalog_name)

    query_region = heasarc.query_region # Bind this call to its original client.
    try:
        try:
            table = catalog_call_with_deadline(lambda: query_region(
                center,
                catalog=catalog_name,
                radius=radius,
                columns="*"
            ), catalog_deadline)
        except TypeError:
            print("columns='*' was not accepted; retrying with default columns.")
            table = catalog_call_with_deadline(lambda: query_region(
                center,
                catalog=catalog_name,
                radius=radius
            ), catalog_deadline)
    except Exception as err:
        print("Query failed for", catalog_name)
        print("Error:", err)
        if isinstance(err, CatalogQueryTimeout) or "system overloaded" in str(err).casefold():
            raise # The caller skips the whole source-removal step for these cases.
        return None

    if table is None or len(table) == 0:
        print("No sources returned from", catalog_name)
        return None

    print("Sources returned:", len(table))
    print("Columns:", table.colnames)

    return table


def find_column_case_insensitive(table, possible_names):
    """
    Find the first matching column, ignoring case.
    """
    lower_to_original = {
        name.lower(): name
        for name in table.colnames
    }

    for desired in possible_names:
        if desired.lower() in lower_to_original:
            return lower_to_original[desired.lower()]

    raise ValueError(
        "Could not find any of these columns: "
        + str(possible_names)
        + "\nAvailable columns are:\n"
        + str(table.colnames)
    )


# -----------------------------------------------------------------------------
# Monte Carlo experiment utilities
# -----------------------------------------------------------------------------
def save_table(results_folder, filename, rows):
    """Save a list of result dictionaries as a CSV table in results_folder."""
    # Each dictionary is one row. Gather all column names (some fits can fail).
    if len(rows) == 0:
        return
    columns = []
    for row in rows:
        for name in row:
            if name not in columns:
                columns.append(name)
    # Replace the finished file atomically, so an interrupt cannot leave a
    # half-written CSV. The per-dataset checkpoint is managed separately.
    path = os.path.join(results_folder, filename)
    temporary = path + '.tmp'
    with open(temporary, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def vote_map(points, max_grid_error, background_scale, num_cpus, center_padding,
             show_detector_output=False, show_progress=False):
    """Build the all-triples map; optionally show a progress bar, not prints."""
    # tqdm writes to stderr, so keep it visible when a bar was requested.
    if show_detector_output:
        return get_histogram(points,max_grid_error,background_scale,num_cpus,
                             center_padding,show_progress=show_progress)
    with redirect_stdout(io.StringIO()):
        return get_histogram(points,max_grid_error,background_scale,num_cpus,
                             center_padding,show_progress=show_progress)


def shortlist(counts, xedges, yedges, k, window):
    """Return top_candidates as arrays; an empty shortlist has shape (0, 2)."""
    # The objective is to select K promising center coordinates from the voting histogram.
    with redirect_stdout(io.StringIO()):
        centers, votes = top_candidates(counts, xedges, yedges, k,
                                                          peak_window=window)
    return np.array(centers).reshape(-1,2), np.array(votes)


def angular_winner(points, records, samples, weight, *, number_to_review=10,
                   n_sectors=8, required_sectors=5, n_rotations=180, min_area_samples=32):
    """Choose the best positive angular score among distinct radial centers.

    Crop area samples to a bounding square only to reduce work. Their weights
    and the sector counts do not change. A zero score is not a detection.
    """
    from poisson_test import distinct_radial_candidates
    ranked = []
    candidates = distinct_radial_candidates(records, number_to_review)
    for rank, record in enumerate(candidates, start=1):
        key = tuple(record['center'])
        # Samples outside this bounding square cannot be in ANY of the annuli.
        # This only reduces the work; it does not change area counts or weights.
        outer = record['outer_control_bounds'][1]
        mask = (abs(samples[:,0]-key[0]) <= outer) & (abs(samples[:,1]-key[1]) <= outer)
        if np.any(mask):
            result = rank_candidates_by_angular_support(
                points, [record], samples[mask], weight, n_sectors=n_sectors,
                required_sectors=required_sectors, n_rotations=n_rotations,
                min_area_samples=min_area_samples)[0]
            result['radial_rank'] = rank
            ranked.append(result)
    # Higher angular score wins; radial probability breaks ties.
    winner = None
    for record in ranked:
        if record['angular_score'] <= 0:
            continue
        if winner is None or record['angular_score'] > winner['angular_score']:
            winner = record
        elif record['angular_score'] == winner['angular_score']:
            # Same tie ordering as original angular ranking.
            key1 = (record['log_p_value'],tuple(record['center']),record['radius'],record['width'])
            key2 = (winner['log_p_value'],tuple(winner['center']),winner['radius'],winner['width'])
            if key1 < key2:
                winner = record
    return winner


def measure(points, centers, eligible, candidate, xedges, yedges,
            true_center, true_radius, method, k, *, dr,
            center_tolerance=100.0, radius_tolerance=0.05, fit_cache=None):
    """Record one search result and, when truth is known, its recovery errors.

    A candidate can be significant but geometrically wrong. Keep failures in
    the output so the success-rate denominator includes every simulation.
    """
    row = {'method':method, 'K':k, 'actual_centers':len(centers),
           'eligible_centers':int(np.sum(eligible)), 'has_candidate':False,
           'score':0.0, 'refine_ok':False, 'recovered':False}
    if true_center is not None:
        errors = np.linalg.norm(centers-true_center, axis=1)
        nearby = errors <= center_tolerance
        row['shortlist_hit'] = bool(np.any(nearby))
        row['eligible_hit'] = bool(np.any(nearby & eligible))
        row['first_good_rank'] = np.flatnonzero(nearby)[0]+1 if np.any(nearby) else np.nan
    if candidate is None:
        return row
    center, radius = candidate['center'], candidate['radius']
    row['has_candidate'] = True
    row['score'] = -candidate['log_p_value'] if method != 'peaks_angular' else candidate['angular_score']
    row['coarse_x'], row['coarse_y'] = center
    row['coarse_radius'] = radius
    row['width'] = candidate['width']
    # These counts, areas, densities and p-values describe the COARSE annulus.
    for name in ['observed','expected','inner_control_count','outer_control_count',
                 'ring_area','inner_control_area','outer_control_area','inner_control_density',
                 'outer_control_density','center_vote','p_value','log_p_value','local_z']:
        row[name] = candidate[name]
    row['winning_rank'] = int(np.argmin(np.linalg.norm(centers-center, axis=1)))+1
    if true_center is not None:
        row['coarse_center_error'] = np.linalg.norm(center-true_center)
        row['coarse_radius_error'] = abs(radius-true_radius)/true_radius
    # Refinement can fail even when there is a radial candidate.
    # Several K values can select the exact same center and radius. The fit
    # uses only those parameters, photons, grid and dr, not the winning width.
    # Reuse it within THIS dataset only; never share this cache across datasets.
    key = (float(center[0]),float(center[1]),float(radius))
    if fit_cache is not None and key in fit_cache:
        fit = fit_cache[key]
    else:
        try:
            fit = refine_circle(points, center, radius, xedges, yedges, dr)
        except (ValueError, RuntimeError):
            fit = None
        if fit_cache is not None:
            fit_cache[key] = fit
    if fit is None:
        return row
    fitted_center, fitted_radius, fit_count = fit['center'], fit['radius'], fit['fit_count']
    row['refine_ok'] = True
    row['fit_x'], row['fit_y'] = fitted_center
    row['fit_radius'], row['fit_photons'] = fitted_radius, fit_count
    if true_center is not None:
        row['center_error'] = np.linalg.norm(fitted_center-true_center)
        row['relative_radius_error'] = abs(fitted_radius-true_radius)/true_radius
        row['x_bias'], row['y_bias'] = fitted_center-true_center
        row['radius_bias'] = fitted_radius-true_radius
        # A circle is classified as geometrically recovered if both center error and relative radius error are within their specified tolerances.
        row['recovered'] = bool(row['center_error'] <= center_tolerance and
                                row['relative_radius_error'] <= radius_tolerance)
    return row


def calibrate(row, null_scores, alpha=0.05):
    """Add the full-search Monte Carlo p-value and detection flags to row.

    Use a matched null distribution. Count ties as equally strong; the +1
    correction avoids a zero p-value and gives a valid Monte Carlo rank test.
    """
    key = (row['total'],row['method'],row['K'])
    null = np.array(null_scores[key])
    row['global_p'] = (1+np.sum(null >= row['score']))/(len(null)+1)
    row['detected'] = bool(row['has_candidate'] and row['global_p'] <= alpha)
    row['correct_detection'] = bool(row['detected'] and row['recovered'])


def wilson(successes, n):
    """Return the lower and upper ends of a 95% binomial confidence interval."""
    # 95% binomial confidence interval, including 0/n and n/n.
    if n == 0:
        return np.nan,np.nan
    p = successes/n
    z = 1.96
    denominator = 1+z*z/n
    middle = (p+z*z/(2*n))/denominator
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return max(0,middle-half),min(1,middle+half)


def get_rows(all_rows, phase, total, signal, method, k, condition='baseline'):
    """Select rows for exactly one simulation condition and search setting."""
    selected = []
    for row in all_rows:
        if (row['phase']==phase and row['total']==total and row['signal_injected']==signal
            and row['method']==method and row['K']==k and row['condition']==condition):
            selected.append(row)
    return selected


def summarize(rows):
    """Summarize success rates, confidence intervals and finite fit errors."""
    if not rows:
        return None
    first = rows[0]
    result = {name:first[name] for name in ['phase','condition','total','signal_injected','method','K']}
    n = len(rows)
    result['n'] = n
    metrics = ['has_candidate','detected','refine_ok']
    if first['signal_injected'] > 0:
        metrics += ['shortlist_hit','eligible_hit','recovered','correct_detection']
    for metric in metrics:
        count = sum(row.get(metric,False) for row in rows)
        low,high = wilson(count,n)
        result[metric+'_count'] = count
        result[metric+'_rate'] = count/n
        result[metric+'_low'],result[metric+'_high'] = low,high
    # Numerical errors use successful fits only; rates above include failures.
    for name in ['center_error','relative_radius_error','coarse_center_error','coarse_radius_error',
                 'x_bias','y_bias','radius_bias','flash_epoch_error_days']:
        values = np.array([row[name] for row in rows if name in row],dtype=float)
        values = values[np.isfinite(values)]
        result[name+'_n'] = len(values)
        if len(values):
            result[name+'_mean'] = np.mean(values)
            result[name+'_median'] = np.median(values)
            result[name+'_std'] = np.std(values,ddof=1) if len(values)>1 else np.nan
            result[name+'_rmse'] = np.sqrt(np.mean(values**2))
    result['mean_retained_signal'] = np.mean([row['signal_retained'] for row in rows])
    result['voting_seconds_median'] = np.median([row['voting_seconds'] for row in rows])
    return result


# -----------------------------------------------------------------------------
# Bayesian estimation: the original five-parameter, complete-ring model
# -----------------------------------------------------------------------------
def log_posterior(parameters, points, field_side, min_radius, max_radius):
    """Log posterior of a uniform background plus a Gaussian radial ring.

    Parameters: x, y, radius, log(sigma), observed signal fraction. The
    complete ring must fit inside the square. Uniform priors in these sampled
    coordinates give a log-uniform width prior. This is not a masked fitter.
    """
    # Sample x, y, radius, log(sigma), signal fraction.
    x,y,r,log_sigma,f = parameters
    # Fixed prior bounds, not derived from the generated truth.
    if not min_radius <= r <= max_radius or not np.log(2) <= log_sigma <= np.log(800) or not 0 < f < 1:
        return -np.inf
    sigma = np.exp(log_sigma)
    if max(abs(x),abs(y))+r+8*sigma >= field_side/2:
        return -np.inf  # require complete ring support for this simple model

    # Normalize the radial surface density over its circular area.
    # 2*pi * integral of t*exp(-(t-R)^2/(2*sigma^2)) dt, from max(0,R-8sigma) to R+8sigma.
    a = max(-8,-r/sigma)
    b = 8
    Z = 2*np.pi*(r*sigma*np.sqrt(2*np.pi)*(ndtr(b)-ndtr(a))
                 + sigma**2*(np.exp(-a*a/2)-np.exp(-b*b/2)))
    radial_distance = np.hypot(points[:,0]-x,points[:,1]-y)
    u = (radial_distance-r)/sigma
    ring_density = np.exp(-0.5*u*u)/Z
    ring_density[abs(u)>8] = 0.0
    background_density = 1/field_side**2
    # Mix the two normalized densities; use ALL photons, not just the fit belt.
    density = (1-f)*background_density + f*ring_density
    # Uniform priors in these sampled coordinates add a constant to log likelihood.
    return np.sum(np.log(density))


def metropolis_chain(chain, points, start, seed, field_side, min_radius, max_radius,
                     warmup, draws):
    """Run one chain, with exactly the original random seed and proposal rule."""
    samples = np.zeros((draws,5))
    scales = np.array([25.,25.,25.,0.15,max(.005,start[4]*.12)])
    rng = np.random.default_rng(seed*10+chain)
    current = start.copy()
    for attempt in range(100):
        trial = start + rng.normal(0,scales*2)
        if np.isfinite(log_posterior(trial, points, field_side, min_radius, max_radius)):
            current = trial
            break
    current_log_p = log_posterior(current, points, field_side, min_radius, max_radius)
    multiplier = 1.0
    accepted_window = 0
    accepted_samples = 0
    for step in range(warmup+draws):
        proposed = current + rng.normal(0,scales*multiplier)
        proposed_log_p = log_posterior(proposed, points, field_side, min_radius, max_radius)
        # log(U) < log(p_new/p_old) is the Metropolis acceptance rule.
        if np.log(rng.random()) < proposed_log_p-current_log_p:
            current = proposed
            current_log_p = proposed_log_p
            if step < warmup:
                accepted_window += 1
            else:
                accepted_samples += 1
        # Tune only during warmup, never during the retained sampling.
        if step < warmup and (step+1)%100 == 0:
            rate = accepted_window/100
            if rate < .20:
                multiplier *= .8
            elif rate > .40:
                multiplier *= 1.2
            multiplier = np.clip(multiplier,.05,10)
            accepted_window = 0
        if step >= warmup:
            # Store the current state even if the proposal was rejected.
            samples[step-warmup,:] = current
    rate = accepted_samples/draws
    samples[:,3] = np.exp(samples[:,3])  # Convert log(sigma) to arcsec.
    return chain,samples,rate


def metropolis(points, start, seed, field_side, min_radius, max_radius, warmup, draws,
               *, num_workers=1, show_progress=False):
    """Run four independent chains serially or in parallel (same model/seeds).

    Tune proposals only during warmup. Output chain order is always 0,1,2,3,
    regardless of which worker finishes first. None,None means invalid start.
    """
    if not 1 <= num_workers <= 4:
        raise ValueError('MCMC num_workers must be from 1 to 4.')
    if not np.isfinite(log_posterior(start,points,field_side,min_radius,max_radius)):
        return None,None
    chains = np.zeros((4,draws,5))
    acceptance = np.zeros(4)
    args = (points,start,seed,field_side,min_radius,max_radius,warmup,draws)
    if num_workers == 1:
        for chain in tqdm(range(4),desc='MCMC chains',disable=not show_progress):
            i,samples,rate = metropolis_chain(chain,*args)
            chains[i],acceptance[i] = samples,rate
    else:
        executor = worker_executor(num_workers)
        jobs = [executor.submit(metropolis_chain,chain,*args) for chain in range(4)]
        try:
            for job in tqdm(as_completed(jobs),total=4,desc='MCMC chains',disable=not show_progress):
                i,samples,rate = job.result()
                chains[i],acceptance[i] = samples,rate
        except BaseException:
            executor.shutdown(wait=False,kill_workers=True)
            raise
    return chains,acceptance


def convergence(chains):
    """Return basic split R-hat and approximate ESS for each parameter.

    These are local mixing diagnostics, not proof of global convergence.
    """
    # Compare the first and second halves of each of the four chains.
    half = chains.shape[1]//2
    split = np.concatenate([chains[:,:half,:],chains[:,-half:,:]],axis=0)
    rhat = np.zeros(5)
    ess = np.zeros(5)
    for i in range(5):
        x = split[:,:,i]
        W = np.mean(np.var(x,axis=1,ddof=1))       # within-chain variance
        B = half*np.var(np.mean(x,axis=1),ddof=1)  # between-chain variance
        variance = (half-1)/half*W + B/half
        if W <= 0 or variance <= 0:
            rhat[i],ess[i] = np.inf,0
            continue
        rhat[i] = np.sqrt(variance/W)
        # Correlation between samples separated by a lag. A chain that moves
        # slowly has fewer effectively independent samples than its length.
        ac = np.zeros(half)
        for chain in x:
            centered = chain-np.mean(chain)
            ac += np.correlate(centered,centered,mode='full')[half-1:]/half
        ac /= len(x)
        rho = 1-(W-ac)/variance
        rho[0] = 1
        # Sum positive adjacent lag pairs until the first nonpositive pair.
        total = 0.0
        previous = np.inf
        for lag in range(0,half-1,2):
            pair = rho[lag]+rho[lag+1]
            if pair <= 0:
                break
            pair = min(pair,previous)
            total += pair
            previous = pair
        correlation_time = max(1,2*total-1)
        ess[i] = x.size/correlation_time
    return rhat,ess


# -----------------------------------------------------------------------------
# Independent simulation workers and restartable experiment checkpoints
# -----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def cached_square_area(field_side, area_sample_power):
    """Build the same Sobol area samples once per worker, not once per task."""
    return sample_square_area(field_side,area_sample_power,seed=110)


def run_one_simulation(task, settings, histogram_workers=1):
    """Run the notebook's complete detector for ONE independent dataset.

    task contains the photon counts, seed and experiment label, plus optional
    physical overrides. settings contains the fixed detector settings. Only
    small dictionaries are sent to the workers; the large area array is made
    once per worker. The parent alone calibrates and saves results.
    """
    from dataset_generator import simulate_fixed_count
    from poisson_test import radial_search, eligible_records
    total,signal,seed,phase = (task[k] for k in ['total','signal','seed','phase'])
    condition = task.get('condition','baseline')
    width = task.get('width',settings['fractional_width'])
    hew = task.get('hew',settings['psf_hew'])
    dust = task.get('dust',settings['dust_kpc'])
    delay = task.get('delay',settings['delay_days'])
    center_side = task.get('center_side',settings['center_region'])
    primary_only = task.get('primary_only',False)
    field_side = settings['field_side']
    peak_window = settings['peak_window']
    primary_k = settings['primary_k']
    candidate_counts = settings['candidate_counts']
    angular_k = settings['angular_k']
    annulus_widths = settings['annulus_widths']
    vote_settings = dict(settings['vote_settings'])
    # No nested multiprocessing or interleaved worker output in the study.
    vote_settings.update(num_cpus=histogram_workers,show_detector_output=False,show_progress=False)
    radial_settings = settings['radial_settings']
    angular_settings = settings['angular_settings']
    recovery_settings = settings['recovery_settings']
    points, true_center, true_radius, info = simulate_fixed_count(total, signal, seed, width, hew,
                                                    dust, delay, center_side, field_side=field_side)
    # Do not measure geometric recovery against invented geometry for null data.
    truth = true_center if signal > 0 else None
    t = time.perf_counter()
    xedges, yedges, histogram, counts, n_bins = vote_map(points, **vote_settings)
    voting_seconds = time.perf_counter()-t
    rows = []
    fit_cache = {}  # One cache for this dataset, not shared across datasets.
    # Evaluate two types of candidate list. Median gating reuses the top-cell list.
    windows = [1] if primary_only else [1, peak_window]
    for window in windows:
        k_values = [primary_k] if primary_only else candidate_counts
        centers, votes = shortlist(counts, xedges, yedges, max(k_values), window)
        t = time.perf_counter()
        records = radial_search(points, centers, votes, widths=annulus_widths, field_side=field_side, **radial_settings)
        radial_seconds = time.perf_counter()-t
        if window == 1:
            rules = ['top_all'] if primary_only else ['top_all','top_median']
        else:
            rules = ['peaks_all']
        for method in rules:
            for k in k_values:
                cs, ok, selected = eligible_records(centers, votes, records, k, method=='top_median')
                winner = selected[0] if len(selected) else None
                row = measure(points, cs, ok, winner, xedges, yedges, truth, true_radius, method, k, fit_cache=fit_cache, **recovery_settings)
                row['radial_seconds_largest_list'] = radial_seconds
                rows.append(row)
        # One additional, separately calibrated angular detector at fixed K.
        if window == peak_window and not primary_only:
            cs, ok, selected = eligible_records(centers, votes, records, angular_k)
            t = time.perf_counter()
            area_points,area_per_point = cached_square_area(field_side,settings['area_sample_power'])
            winner = angular_winner(points, selected, area_points, area_per_point, **angular_settings)
            row = measure(points, cs, ok, winner, xedges, yedges, truth, true_radius,
                          'peaks_angular', angular_k, fit_cache=fit_cache, **recovery_settings)
            row['angular_seconds'] = time.perf_counter()-t
            rows.append(row)
    for row in rows:
        row.update({'phase':phase, 'condition':condition, 'seed':seed,
                    'total':total, 'signal_injected':signal, 'signal_retained':info['num_ring_retained'],
                    'background':total-info['num_ring_retained'], 'width_fraction':width,
                    'psf_hew':hew, 'dust_kpc':dust, 'true_delay_days':delay,
                    'center_region':center_side, 'n_bins':n_bins, 'voting_seconds':voting_seconds})
        if truth is not None:
            row['true_x'], row['true_y'] = true_center
            row['true_radius'] = true_radius
            if row['refine_ok']:
                timing = calculate_event_time(row['fit_radius'], dust, info['observation_time_s'])
                row['estimated_delay_days'] = timing['delay_days']
                row['flash_epoch_error_days'] = (timing['event_time_s']-info['generated_event_time_s'])/86400
    return rows


def json_value(value):
    """Convert NumPy scalar results to ordinary Python values for checkpointing."""
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return value.tolist()
    raise TypeError('Cannot checkpoint '+str(type(value)))


def task_key(task):
    """A deterministic identifier including all physical overrides and labels."""
    return json.dumps(task,sort_keys=True,default=json_value)


def prepare_checkpoints(results_folder, settings, experiment_settings, resume=True):
    """Prevent mixing runs with different scientific settings or module code.

    Worker counts and output flags may change when resuming. Photon/search
    settings, experiment counts, seeds, and the actual Python module contents
    may not. The manifest is deliberately readable rather than a pickle.
    """
    import dataset_generator
    import poisson_test
    paths = [__file__,dataset_generator.__file__,poisson_test.__file__]
    hashes = {}
    for path in paths:
        with open(path,'rb') as file:
            hashes[os.path.basename(path)] = hashlib.sha256(file.read()).hexdigest()
    manifest = {'format':1,'simulation_settings':settings,
                'experiment_settings':experiment_settings,'module_sha256':hashes}
    # Convert tuples/NumPy types to the same representation used on disk.
    manifest = json.loads(json.dumps(manifest,default=json_value,sort_keys=True))
    os.makedirs(results_folder,exist_ok=True)
    path = os.path.join(results_folder,'checkpoint_settings.json')
    if os.path.exists(path):
        if not resume:
            raise ValueError('Results already exist. Choose a new folder or enable resume_simulations.')
        with open(path) as file:
            old = json.load(file)
        if old != manifest:
            raise ValueError('Checkpoint settings or module code differ. Choose a NEW results_folder; do not mix experiments.')
    else:
        if os.listdir(results_folder):
            raise ValueError('Existing output folder has no matching checkpoint manifest. Choose a NEW results_folder.')
        with open(path+'.tmp','w') as file:
            json.dump(manifest,file,indent=2,sort_keys=True)
        os.replace(path+'.tmp',path)
    return manifest


def read_checkpoint(path, tasks):
    """Restore complete datasets; discard only an unfinished final line.

    A complete line contains all rows for one dataset. A notebook interrupt
    or process crash can leave an incomplete last line; no earlier complete
    results are discarded. Unexpected, duplicate or malformed complete rows
    raise an error rather than silently combining different experiments.
    """
    expected = {task_key(task):task for task in tasks}
    if len(expected) != len(tasks):
        raise ValueError('The experiment contains duplicate dataset tasks.')
    finished = {}
    if not os.path.exists(path):
        return finished
    with open(path,'rb+') as file:
        while True:
            position = file.tell()
            line = file.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                file.seek(position)
                file.truncate()
                print('Removed an incomplete final checkpoint line:',os.path.basename(path))
                break
            record = json.loads(line)
            key = task_key(record['task'])
            if key not in expected or key in finished:
                raise ValueError('Unexpected or duplicate dataset in '+path)
            rows = record['rows']
            task = expected[key]
            if not rows or any(row['seed']!=task['seed'] or row['total']!=task['total']
                or row['signal_injected']!=task['signal'] or row['phase']!=task['phase']
                or row['condition']!=task.get('condition','baseline') for row in rows):
                raise ValueError('Invalid dataset checkpoint in '+path)
            finished[key] = rows
    return finished


def run_phase(tasks, settings, results_folder, phase, num_workers=8,
              histogram_workers=1, checkpoint_every=10):
    """Run independent datasets, checkpoint each result, and display progress.

    Only the notebook's main process writes files. Completed tasks are saved
    immediately as one JSON line. Flush every dataset, sync to disk periodically.
    A restarted phase reads those results and computes only missing datasets.
    Return rows in ORIGINAL task order, not completion order (important for
    deterministic MCMC example selection and reproducible CSV ordering).
    """
    if num_workers < 1 or histogram_workers < 1 or checkpoint_every < 1:
        raise ValueError('Worker counts and checkpoint_every must be positive.')
    if num_workers > 1 and histogram_workers != 1:
        raise ValueError('Use one histogram worker inside parallel simulations.')
    path = os.path.join(results_folder,'checkpoint_'+phase+'.jsonl')
    finished = read_checkpoint(path,tasks)
    pending = [task for task in tasks if task_key(task) not in finished]
    if finished:
        print(phase+': restored '+str(len(finished))+'/'+str(len(tasks))+' datasets')
    with open(path,'a',encoding='utf-8') as file, tqdm(
            total=len(tasks),initial=len(finished),desc=phase,unit='dataset') as progress:
        since_sync = 0
        def store(task,rows):
            # The complete dataset is serialized before writing anything.
            nonlocal since_sync
            line = json.dumps({'task':task,'rows':rows},default=json_value)
            file.write(line+'\n')
            file.flush()
            since_sync += 1
            if since_sync >= checkpoint_every:
                os.fsync(file.fileno())
                since_sync = 0
            finished[task_key(task)] = rows
            progress.update(1)
        executor = None
        try:
            if num_workers == 1:
                for task in pending:
                    store(task,run_one_simulation(task,settings,histogram_workers))
            elif pending:
                executor = worker_executor(min(num_workers,len(pending)))
                # Keep at most twice the worker count in flight. Submit a new
                # task whenever one finishes instead of waiting for a whole
                # batch; this helps when some rings take longer to analyze.
                iterator = iter(pending)
                jobs = {}
                for _ in range(min(2*num_workers,len(pending))):
                    task = next(iterator)
                    jobs[executor.submit(run_one_simulation,task,settings,1)] = task
                while jobs:
                    done,_ = wait(jobs,return_when=FIRST_COMPLETED)
                    for job in done:
                        task = jobs.pop(job)
                        store(task,job.result())
                        next_task = next(iterator,None)
                        if next_task is not None:
                            jobs[executor.submit(run_one_simulation,next_task,settings,1)] = next_task
        except BaseException:
            if executor is not None:
                executor.shutdown(wait=False,kill_workers=True)
            raise
        finally:
            file.flush()
            os.fsync(file.fileno())
    rows = []
    for task in tasks:
        # Recreate dictionaries so later calibration does not alter saved raw rows.
        rows.extend(dict(row) for row in finished[task_key(task)])
    return rows
