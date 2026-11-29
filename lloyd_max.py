from scipy.integrate import trapezoid, cumulative_trapezoid
from scipy.special import gamma
from scipy.stats import norm
import numpy as np
import os

def calculate_distortion(x, pdf, levels, boundaries):
    # Calculate distortion
    regions = np.digitize(x, boundaries)
    quantized = levels[regions]

    distortion = trapezoid(
        (x - quantized)**2 * pdf, x
    )

    return distortion

def lloyd_max_calculate_levels_and_boundaries(pdf, x, N, max_iter=10000, tol=1e-8):
    """
    Lloyd-Max scalar quantizer.

    pdf: probability density function evaluated on x
    x: array of sample points
    N: number of quantization levels
    """

    # Normalize PDF
    pdf = pdf / trapezoid(pdf, x)

    # Running integrals, computed once:
    #   F(x) = integral of p        (cumulative probability)
    #   M(x) = integral of t * p    (cumulative first moment)
    F = cumulative_trapezoid(pdf, x, initial=0)
    M = cumulative_trapezoid(x * pdf, x, initial=0)

    # Start the levels at quantiles of the distribution
    levels = np.interp((np.arange(N) + 0.5) / N, F, x)

    for iteration in range(max_iter):

        old_levels = levels.copy()

        # Decision boundaries (midpoints), plus the two ends of the range
        boundaries = (levels[:-1] + levels[1:]) / 2
        edges = np.concatenate(([x[0]], boundaries, [x[-1]]))

        # Mass and first moment of every region at the EXACT boundaries
        mass   = np.diff(np.interp(edges, x, F))
        moment = np.diff(np.interp(edges, x, M))

        # Update reconstruction levels (centroids); skip empty regions
        ok = mass > 0
        levels[ok] = moment[ok] / mass[ok]

        # Check convergence
        if np.max(np.abs(levels - old_levels)) < tol:
            break

    # Final decision boundaries
    boundaries = (levels[:-1] + levels[1:]) / 2

    return levels, boundaries, iteration + 1


# ---------------------------------------------------------------------------
# Disk cache for Lloyd-Max results
# ---------------------------------------------------------------------------

def make_grid(dist, d=None, n_points=None, x_range=5):
    """Return (x, pdf) for the given distribution."""
    if dist == "gaussian":
        n_points = n_points or 10001
        x = np.linspace(-x_range, x_range, n_points)
        return x, norm.pdf(x)
    if dist == "beta":
        if d is None:
            raise ValueError("beta requires d")
        n_points = n_points or 10001
        x = np.linspace(-np.sqrt(d) + 0.0001, np.sqrt(d) - 0.0001, n_points)
        if np.sqrt(d) > x_range:
            x = np.linspace(-x_range, x_range, n_points)
    
        pdf = (gamma(d / 2) /
               (np.sqrt(d) * np.sqrt(np.pi) * gamma((d - 1) / 2))
               ) * (1 - x**2 / d)**((d - 3) / 2)
        return x, pdf
    raise ValueError(f"unknown dist {dist!r}")


def cached_lloyd_max(dist, N, d=None, x_range=5, n_points=None, max_iter=10000, tol=1e-8,
                     recompute=False, verbose=False):
    """
    Lloyd-Max with disk caching.

    dist: "gaussian" or "beta"
    N:    number of quantization levels
    d:    dimension (beta only)
    Returns dict with levels, boundaries, distortion, iterations.
    """
    CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lm_cache")

    x, pdf = make_grid(dist, d, n_points, x_range)
    # Normalize PDF
    pdf = pdf / trapezoid(pdf, x)
    tag = "gaussian" if dist == "gaussian" else f"beta_d{d}"
    fname = f"{tag}_N{N}_xrange{x_range}_pts{len(x)}_it{max_iter}_tol{tol:g}.npz"
    path = os.path.join(CACHE_DIR, fname)

    if not recompute and os.path.exists(path):
        data = np.load(path)
        if verbose:
            print(f"loaded  {fname}")
        return {k: data[k] if data[k].ndim else data[k].item() for k in data.files}

    levels, boundaries, iterations = lloyd_max_calculate_levels_and_boundaries(
        pdf, x, N, max_iter=max_iter, tol=tol)
    distortion = calculate_distortion(x, pdf, levels, boundaries)

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(path, levels=levels, boundaries=boundaries,
             distortion=distortion, iterations=iterations, x=x, pdf=pdf)
    if verbose:
        print(f"computed {fname}")
    return {"levels": levels, "boundaries": boundaries,
            "distortion": float(distortion), "iterations": int(iterations), "x":x, "pdf":pdf}
