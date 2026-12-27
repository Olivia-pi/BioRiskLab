
"""
Multi-factor risk model for BioRiskLab.

This module simulates correlated project outcomes using
three independent types of shared latent risk factors:

1. Biological factor
2. Platform factor
3. Clinical development factor

Statistical assumptions:
- Factor types are mutually independent.
- Residual risks are independent across projects.
- Factor loadings are latent variance contributions.
- Group IDs determine which projects share a factor.
- Loadings are scenario assumptions, not empirically calibrated
  correlations or values inferred directly from text similarity.
"""

import numpy as np

from benchmark.core import ndtri


def _as_1d_float_array(name, values):
    """Convert input to a finite, non-empty 1D float array."""

    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a numeric array."
        ) from exc

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional."
        )

    if array.size == 0:
        raise ValueError(
            f"{name} cannot be empty."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} must contain only finite numbers."
        )

    return array


def _validate_group_ids(name, group_ids, n_projects=None):
    """
    Convert and validate group identifiers.

    None means that a project receives an independent factor
    for this risk dimension.
    """

    if isinstance(group_ids, (str, bytes)):
        raise ValueError(
            f"{name} must be a sequence of group IDs, not a string."
        )

    try:
        groups = tuple(group_ids)
    except TypeError as exc:
        raise ValueError(
            f"{name} must be a sequence of group IDs."
        ) from exc

    if n_projects is not None and len(groups) != n_projects:
        raise ValueError(
            f"{name} must contain one ID per project."
        )

    for group_id in groups:

        if group_id is None:
            continue

        try:
            hash(group_id)
        except TypeError as exc:
            raise ValueError(
                f"Every non-None ID in {name} must be hashable."
            ) from exc

        # NaN cannot reliably serve as a group identifier because
        # NaN is not equal to itself.
        if isinstance(group_id, (float, np.floating)):
            if np.isnan(group_id):
                raise ValueError(
                    f"{name} cannot contain NaN group IDs; "
                    "use None instead."
                )

    return groups


def validate_inputs(
    p,
    lambda_bio,
    lambda_platform,
    lambda_clinical,
):
    """
    Validate success probabilities and factor loadings.

    Each input must be a non-empty one-dimensional array.
    """

    p = _as_1d_float_array("p", p)

    lambda_bio = _as_1d_float_array(
        "lambda_bio", lambda_bio
    )
    lambda_platform = _as_1d_float_array(
        "lambda_platform", lambda_platform
    )
    lambda_clinical = _as_1d_float_array(
        "lambda_clinical", lambda_clinical
    )

    n_projects = len(p)

    if not (
        len(lambda_bio) == n_projects
        and len(lambda_platform) == n_projects
        and len(lambda_clinical) == n_projects
    ):
        raise ValueError(
            "All probability and loading arrays "
            "must have the same length."
        )

    if np.any((p <= 0) | (p >= 1)):
        raise ValueError(
            "Success probabilities must be strictly "
            "between 0 and 1."
        )

    for name, loading in (
        ("lambda_bio", lambda_bio),
        ("lambda_platform", lambda_platform),
        ("lambda_clinical", lambda_clinical),
    ):
        if np.any(loading < 0):
            raise ValueError(
                f"{name} cannot contain negative values."
            )

    total_loading = (
        lambda_bio
        + lambda_platform
        + lambda_clinical
    )

    if np.any(total_loading > 1.0):
        raise ValueError(
            "The sum of factor loadings cannot exceed 1."
        )

    return (
        p,
        lambda_bio,
        lambda_platform,
        lambda_clinical,
    )


def _validate_factor_inputs(
    bio_groups,
    platform_groups,
    clinical_groups,
    lambda_bio,
    lambda_platform,
    lambda_clinical,
):
    """Validate factor loadings and group assignments."""

    lambda_bio = _as_1d_float_array(
        "lambda_bio", lambda_bio
    )
    lambda_platform = _as_1d_float_array(
        "lambda_platform", lambda_platform
    )
    lambda_clinical = _as_1d_float_array(
        "lambda_clinical", lambda_clinical
    )

    n_projects = len(lambda_bio)

    if not (
        len(lambda_platform) == n_projects
        and len(lambda_clinical) == n_projects
    ):
        raise ValueError(
            "All loading arrays must have the same length."
        )

    for name, loading in (
        ("lambda_bio", lambda_bio),
        ("lambda_platform", lambda_platform),
        ("lambda_clinical", lambda_clinical),
    ):
        if np.any(loading < 0):
            raise ValueError(
                f"{name} cannot contain negative values."
            )

    total_loading = (
        lambda_bio
        + lambda_platform
        + lambda_clinical
    )

    if np.any(total_loading > 1.0):
        raise ValueError(
            "The sum of factor loadings cannot exceed 1."
        )

    bio_groups = _validate_group_ids(
        "bio_groups", bio_groups, n_projects
    )
    platform_groups = _validate_group_ids(
        "platform_groups", platform_groups, n_projects
    )
    clinical_groups = _validate_group_ids(
        "clinical_groups", clinical_groups, n_projects
    )

    return (
        bio_groups,
        platform_groups,
        clinical_groups,
        lambda_bio,
        lambda_platform,
        lambda_clinical,
    )


def generate_group_factor(rng, n_worlds, group_ids):
    """
    Generate standard normal factors shared by projects
    belonging to the same group.

    Projects with group_id=None receive independent factors.

    Returns
    -------
    factor : ndarray, shape (n_worlds, n_projects)
    """

    if (
        isinstance(n_worlds, (bool, np.bool_))
        or not isinstance(n_worlds, (int, np.integer))
        or n_worlds <= 0
    ):
        raise ValueError(
            "n_worlds must be a positive integer."
        )

    if not isinstance(rng, np.random.Generator):
        raise ValueError(
            "rng must be a NumPy Generator."
        )

    # Convert the iterable once. This supports generators and
    # avoids relying on len() before consuming the iterable.
    groups = _validate_group_ids(
        "group_ids", group_ids
    )

    n_projects = len(groups)

    factor = np.empty(
        (n_worlds, n_projects),
        dtype=float,
    )

    shared_factors = {}

    for i, group_id in enumerate(groups):

        if group_id is None:
            factor[:, i] = rng.standard_normal(n_worlds)

        else:
            if group_id not in shared_factors:
                shared_factors[group_id] = (
                    rng.standard_normal(n_worlds)
                )

            factor[:, i] = shared_factors[group_id]

    return factor


def simulate_multifactor(
    p,
    bio_groups,
    platform_groups,
    clinical_groups,
    lambda_bio,
    lambda_platform,
    lambda_clinical,
    n_worlds=10000,
    seed=42,
):
    """
    Simulate project outcomes using three shared risk factors.

    Latent outcome for project i:

        Z_i =
            sqrt(lambda_bio_i) * B_i
            + sqrt(lambda_platform_i) * P_i
            + sqrt(lambda_clinical_i) * C_i
            + sqrt(residual_variance_i) * epsilon_i

    where B, P, C and epsilon are standard normal variables.

    The three factor types are assumed mutually independent.
    Residual risks are independent across projects.
    """

    (
        p,
        lambda_bio,
        lambda_platform,
        lambda_clinical,
    ) = validate_inputs(
        p,
        lambda_bio,
        lambda_platform,
        lambda_clinical,
    )

    n_projects = len(p)

    bio_groups = _validate_group_ids(
        "bio_groups", bio_groups, n_projects
    )
    platform_groups = _validate_group_ids(
        "platform_groups", platform_groups, n_projects
    )
    clinical_groups = _validate_group_ids(
        "clinical_groups", clinical_groups, n_projects
    )

    if (
        isinstance(n_worlds, (bool, np.bool_))
        or not isinstance(n_worlds, (int, np.integer))
        or n_worlds <= 0
    ):
        raise ValueError(
            "n_worlds must be a positive integer."
        )

    rng = np.random.default_rng(seed)

    bio_factor = generate_group_factor(
        rng, n_worlds, bio_groups
    )

    platform_factor = generate_group_factor(
        rng, n_worlds, platform_groups
    )

    clinical_factor = generate_group_factor(
        rng, n_worlds, clinical_groups
    )

    residual = rng.standard_normal(
        (n_worlds, n_projects)
    )

    # Match the validated sum: sequential subtraction can round below zero.
    residual_variance = 1.0 - (lambda_bio + lambda_platform + lambda_clinical)
    residual_loading = np.sqrt(residual_variance)

    latent = (
        np.sqrt(lambda_bio)[None, :] * bio_factor
        + np.sqrt(lambda_platform)[None, :] * platform_factor
        + np.sqrt(lambda_clinical)[None, :] * clinical_factor
        + residual_loading[None, :] * residual
    )

    # Choose the threshold so that the marginal success
    # probability of project i equals p[i].
    threshold = -ndtri(p)

    success = latent > threshold[None, :]

    return latent, success


def theoretical_latent_correlation(
    bio_groups,
    platform_groups,
    clinical_groups,
    lambda_bio,
    lambda_platform,
    lambda_clinical,
):
    """
    Calculate the theoretical correlation matrix
    of project latent variables.

    Assumptions:
    - Different factor types are independent.
    - Residuals are independent across projects.
    - Projects sharing a group share the corresponding factor.
    """

    (
        bio_groups,
        platform_groups,
        clinical_groups,
        lambda_bio,
        lambda_platform,
        lambda_clinical,
    ) = _validate_factor_inputs(
        bio_groups,
        platform_groups,
        clinical_groups,
        lambda_bio,
        lambda_platform,
        lambda_clinical,
    )

    n_projects = len(lambda_bio)

    R = np.zeros(
        (n_projects, n_projects),
        dtype=float,
    )

    group_data = (
        (bio_groups, lambda_bio),
        (platform_groups, lambda_platform),
        (clinical_groups, lambda_clinical),
    )

    for groups, loading in group_data:

        for i in range(n_projects):

            if groups[i] is None:
                continue

            for j in range(i + 1, n_projects):

                if groups[i] == groups[j]:

                    contribution = np.sqrt(
                        loading[i] * loading[j]
                    )

                    R[i, j] += contribution
                    R[j, i] += contribution

    # Every latent variable has unit variance by construction.
    np.fill_diagonal(R, 1.0)

    return R


def validate_correlation_matrix(R, tolerance=1e-10):
    """
    Check whether a matrix is a valid correlation matrix.

    Checks:
    - Square and non-empty
    - Finite numeric entries
    - Symmetry
    - Unit diagonal
    - Positive semidefiniteness
    """

    try:
        R = np.asarray(R, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Correlation matrix must be numeric."
        ) from exc

    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(
            "Correlation matrix must be square."
        )

    if R.shape[0] == 0:
        raise ValueError(
            "Correlation matrix cannot be empty."
        )

    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "tolerance must be numeric."
        ) from exc

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            "tolerance must be finite and non-negative."
        )

    if not np.all(np.isfinite(R)):
        raise ValueError(
            "Correlation matrix must contain finite numbers."
        )

    if not np.allclose(
        R, R.T, atol=tolerance, rtol=0
    ):
        raise ValueError(
            "Correlation matrix must be symmetric."
        )

    if not np.allclose(
        np.diag(R),
        1.0,
        atol=tolerance,
        rtol=0,
    ):
        raise ValueError(
            "Diagonal entries must equal 1."
        )

    eigenvalues = np.linalg.eigvalsh(R)

    if np.min(eigenvalues) < -tolerance:
        raise ValueError(
            "Matrix is not positive semidefinite."
        )

    return eigenvalues


if __name__ == "__main__":

    p = np.array([0.30, 0.30, 0.30])

    bio_groups = ["X", "X", "Y"]
    platform_groups = ["P1", "P2", "P1"]
    clinical_groups = ["C1", "C1", "C2"]

    lambda_bio = np.array([0.4, 0.4, 0.4])
    lambda_platform = np.array([0.3, 0.3, 0.3])
    lambda_clinical = np.array([0.1, 0.1, 0.1])

    latent, success = simulate_multifactor(
        p,
        bio_groups,
        platform_groups,
        clinical_groups,
        lambda_bio,
        lambda_platform,
        lambda_clinical,
        n_worlds=10000,
        seed=42,
    )

    theoretical_R = theoretical_latent_correlation(
        bio_groups,
        platform_groups,
        clinical_groups,
        lambda_bio,
        lambda_platform,
        lambda_clinical,
    )

    empirical_R = np.corrcoef(
        latent,
        rowvar=False,
    )

    eigenvalues = validate_correlation_matrix(
        theoretical_R
    )

    print("Marginal success rates:")
    print(success.mean(axis=0))

    print("\nTheoretical correlation matrix:")
    print(theoretical_R)

    print("\nEmpirical correlation matrix:")
    print(empirical_R)

    print("\nEigenvalues:")
    print(eigenvalues)
