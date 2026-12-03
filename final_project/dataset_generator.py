"""Make artificial photon positions to test the circle-search algorithm.

The generated notebook calls generate_dataset. The final project also uses
simulate_fixed_count to keep the total number of observed photons constant. It makes a uniform background
plus a ring of known center/radius, adds Gaussian positional blur, crops the
ring to a square field, shuffles the photons, and optionally returns metadata.
All position units are arcseconds; metadata times use seconds or days as named.

generate_dataset_without_time is an unused position-only alternative, with a
different default field side (15000 vs 30000 arcsec). generate_dataset_old is
an unused earlier toy example. Keep them for reference; read generate_dataset
first. A caller's arguments override the function defaults shown below.

This is a controlled geometry experiment, not a calibrated eROSITA event
simulator: fixed photon counts, uniform background and ring angle, a Gaussian
PSF approximation, no photon energies/exposure map or time-dependent expansion.

Instrument/model references retained from the supplied version:
https://erosita.mpe.mpg.de/dr1/eROSITA_technical/flight_calibration.html
https://academic.oup.com/mnras/article/526/2/2605/7284396
"""

import numpy as np

#--------------------------------------------------------------------------------------------------------------

# Generate a ring mixed with random background; return the true geometry too.
def generate_dataset(
    num_random_points=2300,
    num_points_on_circle=60,
    seed=110,
    *,
    fractional_width=0.10,
    psf_hew_arcsec=30.0,
    delay_days_range=(1.0, 180.0),
    dust_kpc_range=(0.5, 5.0),
    random_points_region=30000.0,
    center_region=6000.0,
    observation_start_s=0.0,
    observation_duration_s=1000.0,
    return_metadata=False,
    verbose=True,
):
    """Make a simulated observation with a known ring center and radius.

    Adjustable inputs (all positions and widths in arcsec)
    -----------------------------------------------------
    num_random_points: uniform background count (integer >= 0).
    num_points_on_circle: injected ring count (integer >= 0, before cropping).
        Use 0 for background-only simulations. Higher counts make the
        all-triples detector much slower.
    seed: nonnegative integer for a repeatable random realization, or None.
    fractional_width: full intrinsic ring width / radius, before blur.
        0.10 means a radial offset of +/- 5%. Valid range [0, 2);
        0.02-0.20 is an example sensitivity range, not a physical limit.
    psf_hew_arcsec: half-energy diameter of the Gaussian blur (>= 0).
        Zero means no blur; 10/30/60 are example sensitivity settings.
    delay_days_range, dust_kpc_range: two positive ordered bounds in days
        and kpc. Equal endpoints fix a value; otherwise draw log-uniformly.
        These inputs determine the radius in the distant-source model.
    random_points_region: full side of the observed square (> 0).
        Default 30000: coordinates run from -15000 to +15000 on each axis.
    center_region: full side of the center-draw square, between 0 and
        random_points_region. Zero fixes the true center at the origin.
    observation_start_s: time in seconds relative to an arbitrary reference.
    observation_duration_s: duration in seconds (>= 0). The ring is static;
        its photon positions do not expand with time.
    return_metadata: True adds a dictionary of physical values and times.
    verbose: True prints the generated geometry and counts.

    Returns (points, center, radius), plus metadata if requested. The points
    are shuffled; the detector sees no signal labels. A ring crossing the
    observation boundary loses photons. The true geometry is for checking
    recovery only. The model uses uniform background and ring angle, uniform
    radial offsets, and Gaussian blur; it is not a full instrument simulator.
    """
    for name, value in (("num_random_points", num_random_points),
                        ("num_points_on_circle", num_points_on_circle)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")

    settings = [fractional_width, psf_hew_arcsec, random_points_region, center_region]
    if not np.isfinite(settings).all():
        raise ValueError("Widths and field sizes must be finite.")
    if not 0 <= fractional_width < 2 or psf_hew_arcsec < 0:
        raise ValueError("Require 0 <= fractional_width < 2 and psf_hew_arcsec >= 0.")
    if random_points_region <= 0 or not 0 <= center_region <= random_points_region:
        raise ValueError("Require field size > 0 and 0 <= center_region <= field size.")

    delay_bounds = np.asarray(delay_days_range, dtype=float)
    dust_bounds = np.asarray(dust_kpc_range, dtype=float)
    for name, bounds in (("delay_days_range", delay_bounds), ("dust_kpc_range", dust_bounds)):
        if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                or np.any(bounds <= 0) or bounds[1] < bounds[0]):
            raise ValueError(f"{name} must be two positive, ordered finite values.")

    # Time is measured in seconds from an arbitrary reference epoch.
    if not np.isfinite([observation_start_s, observation_duration_s]).all() or observation_duration_s < 0:
        raise ValueError("Observation start must be finite; duration must be finite and nonnegative.")

    rng = np.random.default_rng(seed)

    # Draw the true geometry first. With the same seed, changing the photon
    # counts leaves the true center, dust distance and nominal radius unchanged.
    center = (rng.random(2) - 0.5) * center_region
    dust_distance_kpc = float(np.exp(rng.uniform(*np.log(dust_bounds))))
    delay_days = float(np.exp(rng.uniform(*np.log(delay_bounds))))

    # theta = sqrt(2*c*delay/d_dust), for a distant source and Galactic dust.
    # The delay is relative to direct X-ray arrival, not necessarily a GW trigger.
    speed_of_light_m_s = 299792458.0
    seconds_per_day = 86400.0
    meters_per_kpc = 3.085677581491367e19
    c_kpc_per_day = speed_of_light_m_s * seconds_per_day / meters_per_kpc
    arcsec_per_radian = 180.0 * 3600.0 / np.pi

    radius = float(np.sqrt(2.0 * c_kpc_per_day * delay_days / dust_distance_kpc)
                   * arcsec_per_radian)
    min_radius = float(np.sqrt(2.0 * c_kpc_per_day * delay_bounds[0] / dust_bounds[1])
                       * arcsec_per_radian)
    max_radius = float(np.sqrt(2.0 * c_kpc_per_day * delay_bounds[1] / dust_bounds[0])
                       * arcsec_per_radian)

    # Background is uniform over the square; ring photons are uniform in angle.
    # A uniform radial offset is a toy width distribution, not uniform area
    # density inside the annulus.
    random_points = (rng.random((num_random_points, 2)) - 0.5) * random_points_region

    # Draw offsets uniformly from -width/2 to +width/2 and angles from 0 to 2*pi.
    # This is an intrinsic ring-width model, before the instrument blur.
    radial_spread = fractional_width * radius
    random_radial_spread = (rng.random(num_points_on_circle) - 0.5) * radial_spread
    random_angles = rng.random(num_points_on_circle) * 2 * np.pi

    points_on_circle = (
        center
        + (
            (radius + random_radial_spread)
            * np.vstack([np.cos(random_angles), np.sin(random_angles)])
        ).T
    )

    # Convert the half-energy diameter to Gaussian sigma for x and y.
    # HEW = 2*sqrt(2*ln(2))*sigma for a circular 2D Gaussian.
    # This approximation ignores real PSF wings and energy dependence.
    psf_sigma_arcsec = psf_hew_arcsec / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    points_on_circle += rng.normal(0.0, psf_sigma_arcsec, size=points_on_circle.shape)

    # Keep only ring photons that land inside the observed square after blur.
    # A partially visible ring will therefore have fewer retained signal photons.
    half_field = random_points_region / 2.0
    visible = np.all(np.abs(points_on_circle) <= half_field, axis=1)
    points_on_circle = points_on_circle[visible]

    points = np.concatenate([random_points, points_on_circle])
    rng.shuffle(points, axis=0)

    # Give each shuffled photon a time. The ring is a static snapshot;
    # these times are not used by the detector and do not expand the ring.
    photon_time_s = observation_start_s + rng.uniform(
        0.0, observation_duration_s, size=len(points)
    )
    observation_time_s = observation_start_s + observation_duration_s / 2.0
    generated_event_time_s = observation_time_s - delay_days * seconds_per_day

    if verbose:
        print("Generated Center [arcsec]:", center)
        print("Generated Radius [arcsec]:", radius)
        print("Dust distance [kpc]:", dust_distance_kpc)
        print("Delay since direct X-ray flash [days]:", delay_days)
        print("Allowed nominal radius range [arcsec]:", (min_radius, max_radius))
        print("Intrinsic full radial width [arcsec]:", radial_spread)
        print("Gaussian PSF HEW / sigma [arcsec]:", psf_hew_arcsec, psf_sigma_arcsec)
        print("Ring photons injected / retained:", num_points_on_circle, len(points_on_circle))
        if num_points_on_circle == 0:
            print("Background-only control: no ring is present; geometry is unused.")

    if return_metadata:
        metadata = {
            # Same row order as points; event time means direct X-ray flash arrival.
            "photon_time_s": photon_time_s,
            "observation_start_s": float(observation_start_s),
            "observation_duration_s": float(observation_duration_s),
            "observation_time_s": float(observation_time_s),
            "generated_event_time_s": float(generated_event_time_s),
            "seed": seed,
            "coordinate_unit": "arcsec",
            "dust_distance_kpc": dust_distance_kpc,
            "delay_days": delay_days,
            "min_radius": min_radius,
            "max_radius": max_radius,
            "fractional_width": float(fractional_width),
            "radial_spread": float(radial_spread),
            "psf_hew_arcsec": float(psf_hew_arcsec),
            "psf_sigma_arcsec": float(psf_sigma_arcsec),
            "num_random_points": int(num_random_points),
            "num_ring_injected": int(num_points_on_circle),
            "num_ring_retained": len(points_on_circle),
            "bounds": (-half_field, half_field, -half_field, half_field),
            "sampling": "log-uniform delay and dust distance; benchmark only",
        }
        return points, center, radius, metadata

    # Preserve the original three-value return by default.
    return points, center, radius

#--------------------------------------------------------------------------------------------------------------

def generate_dataset_without_time(
    num_random_points=2300,
    num_points_on_circle=60,
    seed=110,
    *,
    fractional_width=0.10,
    psf_hew_arcsec=30.0,
    delay_days_range=(1.0, 180.0),
    dust_kpc_range=(0.5, 5.0),
    random_points_region=15000.0,
    center_region=6000.0,
    return_metadata=False,
    verbose=True,
):
    """UNUSED position-only alternative; the attached notebook calls generate_dataset.

    The position/width/PSF/count/seed parameters have the same meanings and valid
    ranges described in generate_dataset. The default square side is 15000 arcsec
    here instead of 30000. Supply the same position settings to compare variants.
    This version has no observation_start_s or observation_duration_s and returns
    no time metadata. It draws the same kind of geometry, blur, crop, and shuffle.
    Return three values, or a fourth metadata dictionary if return_metadata=True.
    """
    for name, value in (("num_random_points", num_random_points),
                        ("num_points_on_circle", num_points_on_circle)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")

    settings = [fractional_width, psf_hew_arcsec, random_points_region, center_region]
    if not np.isfinite(settings).all():
        raise ValueError("Widths and field sizes must be finite.")
    if not 0 <= fractional_width < 2 or psf_hew_arcsec < 0:
        raise ValueError("Require 0 <= fractional_width < 2 and psf_hew_arcsec >= 0.")
    if random_points_region <= 0 or not 0 <= center_region <= random_points_region:
        raise ValueError("Require field size > 0 and 0 <= center_region <= field size.")

    delay_bounds = np.asarray(delay_days_range, dtype=float)
    dust_bounds = np.asarray(dust_kpc_range, dtype=float)
    for name, bounds in (("delay_days_range", delay_bounds), ("dust_kpc_range", dust_bounds)):
        if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                or np.any(bounds <= 0) or bounds[1] < bounds[0]):
            raise ValueError(f"{name} must be two positive, ordered finite values.")

    rng = np.random.default_rng(seed)

    # Draw the true geometry first. With the same seed, changing the photon
    # counts leaves the true center, dust distance and nominal radius unchanged.
    center = (rng.random(2) - 0.5) * center_region
    dust_distance_kpc = float(np.exp(rng.uniform(*np.log(dust_bounds))))
    delay_days = float(np.exp(rng.uniform(*np.log(delay_bounds))))

    # theta = sqrt(2*c*delay/d_dust), for a distant source and Galactic dust.
    # The delay is relative to direct X-ray arrival, not necessarily a GW trigger.
    speed_of_light_m_s = 299792458.0
    seconds_per_day = 86400.0
    meters_per_kpc = 3.085677581491367e19
    c_kpc_per_day = speed_of_light_m_s * seconds_per_day / meters_per_kpc
    arcsec_per_radian = 180.0 * 3600.0 / np.pi

    radius = float(np.sqrt(2.0 * c_kpc_per_day * delay_days / dust_distance_kpc)
                   * arcsec_per_radian)
    min_radius = float(np.sqrt(2.0 * c_kpc_per_day * delay_bounds[0] / dust_bounds[1])
                       * arcsec_per_radian)
    max_radius = float(np.sqrt(2.0 * c_kpc_per_day * delay_bounds[1] / dust_bounds[0])
                       * arcsec_per_radian)

    # Background is uniform over the square; ring photons are uniform in angle.
    # A uniform radial offset is a toy width distribution, not uniform area
    # density inside the annulus.
    random_points = (rng.random((num_random_points, 2)) - 0.5) * random_points_region

    # Draw offsets uniformly from -width/2 to +width/2 and angles from 0 to 2*pi.
    # This is an intrinsic ring-width model, before the instrument blur.
    radial_spread = fractional_width * radius
    random_radial_spread = (rng.random(num_points_on_circle) - 0.5) * radial_spread
    random_angles = rng.random(num_points_on_circle) * 2 * np.pi

    points_on_circle = (
        center
        + (
            (radius + random_radial_spread)
            * np.vstack([np.cos(random_angles), np.sin(random_angles)])
        ).T
    )

    # Convert the half-energy diameter to Gaussian sigma for x and y.
    # HEW = 2*sqrt(2*ln(2))*sigma for a circular 2D Gaussian.
    # This approximation ignores real PSF wings and energy dependence.
    psf_sigma_arcsec = psf_hew_arcsec / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    points_on_circle += rng.normal(0.0, psf_sigma_arcsec, size=points_on_circle.shape)

    # Keep only ring photons that land inside the observed square after blur.
    # A partially visible ring will therefore have fewer retained signal photons.
    half_field = random_points_region / 2.0
    visible = np.all(np.abs(points_on_circle) <= half_field, axis=1)
    points_on_circle = points_on_circle[visible]

    points = np.concatenate([random_points, points_on_circle])
    rng.shuffle(points, axis=0)

    if verbose:
        print("Generated Center [arcsec]:", center)
        print("Generated Radius [arcsec]:", radius)
        print("Dust distance [kpc]:", dust_distance_kpc)
        print("Delay since direct X-ray flash [days]:", delay_days)
        print("Allowed nominal radius range [arcsec]:", (min_radius, max_radius))
        print("Intrinsic full radial width [arcsec]:", radial_spread)
        print("Gaussian PSF HEW / sigma [arcsec]:", psf_hew_arcsec, psf_sigma_arcsec)
        print("Ring photons injected / retained:", num_points_on_circle, len(points_on_circle))
        if num_points_on_circle == 0:
            print("Background-only control: no ring is present; geometry is unused.")

    if return_metadata:
        metadata = {
            "seed": seed,
            "coordinate_unit": "arcsec",
            "dust_distance_kpc": dust_distance_kpc,
            "delay_days": delay_days,
            "min_radius": min_radius,
            "max_radius": max_radius,
            "fractional_width": float(fractional_width),
            "radial_spread": float(radial_spread),
            "psf_hew_arcsec": float(psf_hew_arcsec),
            "psf_sigma_arcsec": float(psf_sigma_arcsec),
            "num_random_points": int(num_random_points),
            "num_ring_injected": int(num_points_on_circle),
            "num_ring_retained": len(points_on_circle),
            "bounds": (-half_field, half_field, -half_field, half_field),
            "sampling": "log-uniform delay and dust distance; benchmark only",
        }
        return points, center, radius, metadata

    # Preserve the original three-value return by default.
    return points, center, radius

#--------------------------------------------------------------------------------------------------------------

# Generate a ring mixed with random background; return the true geometry too.
def generate_dataset_old():

    """UNUSED original toy generator, with all settings fixed inside the function.

    Draw 2300 uniform background points and 60 ring photons, choose a center
    and a radius between 1000 and 1500 arcsec, give the ring a full radial width
    of 100 arcsec, and shuffle. There is no PSF blur, timing, or dust-delay model.
    Return (points, true_center, true_radius). Adjust the active generate_dataset
    call in the notebook rather than this legacy function for current experiments.
    """
    num_random_points = 2300  # Nonnegative background count; legacy example.
    num_points_on_circle = 60  # Nonnegative ring count; 0 tests only background.

    random_points_region = 15000  # Arcsec: positive full square side.
    center_region = 6000  # Arcsec: full center-draw side, between 0 and field side.
    min_radius = 1000  # Arcsec: positive lower bound, below max_radius.
    max_radius = 1500  # Arcsec: upper bound; chosen toy range, not a physical limit.
    radial_spread = 100  # Arcsec: full width; keep below 2*min_radius.

    # Fixed seed makes the generated example reproducible.
    rng = np.random.default_rng(110)
    # Background coordinates fill a square centered on zero.
    random_points = (rng.random((num_random_points, 2)) - 0.5) * random_points_region

    # Choose the injected center and radius; these are used later to check the fit.
    center = (rng.random(2) - 0.5) * center_region
    radius = min_radius + (max_radius - min_radius) * rng.random()
    # Radial offsets span roughly -radial_spread/2 to +radial_spread/2.
    random_radial_spread = (rng.random(num_points_on_circle) - 0.5) * radial_spread
    random_angles = rng.random(num_points_on_circle) * 2 * np.pi

    # Convert each angle and perturbed radius into an [x, y] photon position.
    # The transpose arranges the result as one coordinate pair per row.
    points_on_circle = (
        center
        + (
            (radius + random_radial_spread)
            * np.vstack([np.cos(random_angles), np.sin(random_angles)])
        ).T
    )

    points = np.concatenate([random_points, points_on_circle])
    # Mix the rows so ring points are not grouped at the end.
    rng.shuffle(points, axis=0)

    print("Generated Center:", center)
    print("Generated Radius:", radius)

    return points, center, radius

#--------------------------------------------------------------------------------------------------------------


# Fixed-count simulation for the Astrostatistics study.
def simulate_fixed_count(total, signal, seed, width=0.10, hew=30.0,
                         dust=2.0, delay=90.0, center_side=6000.0, *,
                         field_side=30000.0):
    """Generate a fixed observed count for the Monte Carlo experiments.

    signal is the injected ring count, before cropping. Missing ring photons
    are replaced by uniform background photons. This keeps the observed total
    equal to total so the matching fixed-count null calibration is valid.
    width is a full intrinsic fractional width, hew is in arcsec, dust in kpc,
    delay in days, and center_side/field_side are full side lengths in arcsec.
    """
    if not isinstance(total, (int, np.integer)) or not isinstance(signal, (int, np.integer)) or not 0 <= signal <= total:
        raise ValueError("Require integer counts with 0 <= signal <= total.")
    
    # Uses the generator, fixing the physical parameters for this experiment.
    points, true_center, true_radius, info = generate_dataset(
        num_random_points=total-signal, num_points_on_circle=signal, seed=seed,
        fractional_width=width, psf_hew_arcsec=hew,
        dust_kpc_range=(dust, dust), delay_days_range=(delay, delay),
        random_points_region=field_side, center_region=center_side,
        return_metadata=True, verbose=False)
    
    # Replace cropped signal photons with independent uniform background photons if part of the ring is outside the field.
    missing = total - len(points)
    if missing > 0:
        # Use a separate random stream for replacement background photons.
        rng = np.random.default_rng(None if seed is None else seed + 90000000)
        extra = rng.uniform(-field_side/2, field_side/2, (missing, 2))
        points = np.vstack([points, extra])
        # Shuffle indices instead of just positions, so the extra timestamps
        # can be kept in the same order as the photon rows.
        order = np.arange(len(points))
        rng.shuffle(order)
        points = points[order]
        extra_times = info['observation_start_s'] + rng.uniform(
            0, info['observation_duration_s'], size=missing)
        info['photon_time_s'] = np.concatenate([info['photon_time_s'], extra_times])[order]
        info['num_random_points'] += missing
    info['num_background_added'] = missing
    return points, true_center, true_radius, info
