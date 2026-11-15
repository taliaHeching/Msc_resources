from scipy.integrate import trapezoid
import numpy as np

def lloyd_max(pdf, x, N, max_iter=200, tol=1e-8):
    """
    Lloyd-Max scalar quantizer.

    pdf: probability density function evaluated on x
    x: array of sample points
    N: number of quantization levels
    """

    # Normalize PDF
    pdf = pdf / trapezoid(pdf, x)

    # Initialize reconstruction levels using equally spaced points
    levels = np.linspace(x[0], x[-1], N)

    for iteration in range(max_iter):

        old_levels = levels.copy()

        # Decision boundaries (midpoints)
        boundaries = (levels[:-1] + levels[1:]) / 2

        # Assign each x to a quantization region
        regions = np.digitize(x, boundaries)

        # Update reconstruction levels
        for i in range(N):
            mask = regions == i

            if np.any(mask):
                mass = trapezoid(pdf[mask], x[mask])
                if mass > 0:
                    levels[i] = trapezoid(
                        x[mask] * pdf[mask], x[mask]
                    ) / mass

        # Check convergence
        if np.max(np.abs(levels - old_levels)) < tol:
            break

    # Final decision boundaries
    boundaries = (levels[:-1] + levels[1:]) / 2

    # Calculate distortion
    regions = np.digitize(x, boundaries)
    quantized = levels[regions]

    distortion = trapezoid(
        (x - quantized)**2 * pdf, x
    )

    return levels, boundaries, distortion, iteration + 1

def calculate_distortion(x, pdf, levels, boundaries):
    # Calculate distortion
    regions = np.digitize(x, boundaries)
    quantized = levels[regions]

    distortion = trapezoid(
        (x - quantized)**2 * pdf, x
    )

    return distortion

def lloyd_max_calculate_levels_and_boundaries(pdf, x, N, max_iter=200, tol=1e-8):
    """
    Lloyd-Max scalar quantizer.

    pdf: probability density function evaluated on x
    x: array of sample points
    N: number of quantization levels
    """

    # Normalize PDF
    pdf = pdf / trapezoid(pdf, x)

    # Initialize reconstruction levels using equally spaced points
    levels = np.linspace(x[0], x[-1], N)

    for iteration in range(max_iter):

        old_levels = levels.copy()

        # Decision boundaries (midpoints)
        boundaries = (levels[:-1] + levels[1:]) / 2

        # Assign each x to a quantization region
        regions = np.digitize(x, boundaries)

        # Update reconstruction levels
        for i in range(N):
            mask = regions == i

            if np.any(mask):
                mass = trapezoid(pdf[mask], x[mask])
                if mass > 0:
                    levels[i] = trapezoid(
                        x[mask] * pdf[mask], x[mask]
                    ) / mass

        # Check convergence
        if np.max(np.abs(levels - old_levels)) < tol:
            break

    # Final decision boundaries
    boundaries = (levels[:-1] + levels[1:]) / 2


    return levels, boundaries, iteration + 1
