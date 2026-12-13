"""
Parallel multi-start optimization of the model parameters that minimise the
mismatch against an eccentric NR hybrid.

Supported approximants (from hybrid_match):
    DALI   (teobresums) : optimises eccentricity, mean anomaly, f_ref
    PHENOM (IMRPhenomXP): optimises f_ref only (it is a quasi-circular model,
                          so eccentricity and anomaly do not enter)

The algorithm:
    1. Generate random candidates.
    2. Evaluate their mismatches in parallel.
    3. Select the best n_starts candidates.
    4. Run independent Nelder-Mead optimizations in parallel.
    5. Return the best optimized result.
"""

import numpy as np

from joblib import Parallel, delayed
from scipy import optimize

from hybrid_match import get_match, PHENOM, DALI


FREF_BOUNDS = (12.0, 25.0)  # Hz


# ==================================================
# Retrieve simulation parameters
# ==================================================

def _get_simulation_parameters(code, simulations):
    """Return (q, e0, l0) for a simulation code."""

    code = str(code)

    if isinstance(simulations, dict):

        value = simulations[code]

        if all(
            hasattr(value, attr)
            for attr in (
                "reference_mass_ratio",
                "initial_orbital_eccentricity"
            )
        ):

            q = value.reference_mass_ratio
            e0 = value.initial_orbital_eccentricity
            l0 = getattr(value, "mean_anomaly", np.nan)

            return float(q), float(e0), float(l0)

        if len(value) < 3:
            raise ValueError(
                f"simulations[{code!r}] must contain (q, e0, l0)."
            )

        return tuple(map(float, value[:3]))

    for row in simulations:

        row_code, q, e0, l0 = row

        if str(row_code) == code:
            return float(q), float(e0), float(l0)

    raise KeyError(
        f"Simulation code {code!r} was not found."
    )


# ==================================================
# Map optimizer vector <-> (ecc, anomaly, fref)
# ==================================================

def _unpack(params, approximant):
    """
    Convert the optimizer's parameter vector into (ecc, anomaly, fref).

    DALI  : params = (ecc, anomaly, fref)
    PHENOM: params = (fref,)   -> ecc = anomaly = 0 (ignored by the model)
    """
    params = np.atleast_1d(np.asarray(params, dtype=float))

    if approximant == DALI:
        ecc, anomaly, fref = params
    elif approximant == PHENOM:
        ecc, anomaly, fref = 0.0, 0.0, params[0]
    else:
        raise ValueError(
            f"approximant must be '{PHENOM}' or '{DALI}', "
            f"got '{approximant}'"
        )

    return float(ecc), float(anomaly), float(fref)


# ==================================================
# Evaluate one parameter combination
# ==================================================

def _evaluate_one(
    params,
    *,
    code,
    mass,
    mass_ratio,
    iota,
    distance,
    approximant,
    get_match_function
):

    """Evaluate one parameter vector and return mismatch."""

    try:

        ecc, anomaly, fref = _unpack(params, approximant)

        result = get_match_function(
            code=code,
            M=mass,
            iota=iota,
            DL=distance,
            q=mass_ratio,
            approximant=approximant,
            ecc=ecc,
            anomaly=anomaly,
            fref=fref,
        )

        mismatch = (
            result[0]
            if isinstance(result, (tuple, list))
            else result
        )

        mismatch = float(mismatch)

        if not np.isfinite(mismatch):
            return np.inf

        return mismatch

    except Exception:

        return np.inf


# ==================================================
# One independent Nelder-Mead optimization
# ==================================================

def _run_nelder_mead(
    initial_guess,
    bounds,
    objective_args
    # maxiter,
    # xatol,
    # fatol
):

    """Run one independent Nelder-Mead optimization."""

    def objective(params):

        return _evaluate_one(
            params,
            **objective_args
        )

    result = optimize.minimize(
        objective,
        x0=initial_guess,
        method="Nelder-Mead",
        bounds=bounds,
        # options={
        #     "maxiter": maxiter,
        #     "xatol": xatol,
        #     "fatol": fatol,
        #     "disp": False,
        # },
    )

    return result


# ==================================================
# Main optimization function
# ==================================================

def optimize_match(
    code,
    mass,
    mass_ratio,
    iota,
    distance,
    simulations,
    approximant=DALI,
    n_trials=1500,
    n_starts=20,
    n_jobs=20,
    seed=None,
    maxiter=300,
    xatol=1e-7,
    fatol=1e-8,
):

    """
    Parallel random search followed by parallel multi-start
    Nelder-Mead optimization.

    Parameters
    ----------
    code : str or int
        Simulation identifier.

    mass : float
        Total mass in solar masses.

    mass_ratio : float
        Binary mass ratio.

    iota : float
        Inclination in radians.

    distance : float
        Luminosity distance in Mpc.

    simulations : dict or iterable
        Simulation metadata:
            {code: (q, e0, l0)}
        or rows of:
            (code, q, e0, l0)

    approximant : str
        DALI ("teobresums", default) or PHENOM ("IMRPhenomXP").
        DALI optimises (ecc, anomaly, fref); PHENOM optimises fref only.

    n_trials : int
        Number of random initial candidates.

    n_starts : int
        Number of independent Nelder-Mead optimizations.

    n_jobs : int
        Number of parallel workers.

    seed : int or None
        Random number seed.

    maxiter : int
        Maximum Nelder-Mead iterations per starting point.

    xatol, fatol : float
        Nelder-Mead convergence tolerances.

    Returns
    -------
    optimal_pair : tuple
        Optimized (eccentricity, anomaly, initial frequency).
        For PHENOM, eccentricity and anomaly are returned as 0.0.

    minimum_mismatch : float
        Minimum mismatch.
    """

    # ==================================================
    # Input validation
    # ==================================================

    if approximant not in (PHENOM, DALI):
        raise ValueError(
            f"approximant must be '{PHENOM}' or '{DALI}', "
            f"got '{approximant}'"
        )

    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")

    if n_starts < 1:
        raise ValueError("n_starts must be at least 1.")

    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1.")

    if n_starts > n_trials:
        n_starts = n_trials

    code = str(code)

    # ==================================================
    # Initial simulation parameters
    # ==================================================

    _, e0, _ = _get_simulation_parameters(
        code,
        simulations
    )

    # ==================================================
    # Parameter bounds
    # ==================================================

    if approximant == DALI:

        bounds = [
            (
                0.03,
                min(0.999999, e0 + 0.2)
            ),                              # Eccentricity

            (-np.pi, np.pi),                # Anomaly

            FREF_BOUNDS,                    # Initial frequency (Hz)
        ]

    else:  # PHENOM: only f_ref matters

        bounds = [FREF_BOUNDS]

    # ==================================================
    # Generate random candidates
    # ==================================================

    rng = np.random.default_rng(seed)

    candidates = np.column_stack([
        rng.uniform(lo, hi, n_trials)
        for lo, hi in bounds
    ])

    objective_args = dict(

        code=code,
        mass=mass,
        mass_ratio=mass_ratio,
        iota=iota,
        distance=distance,
        approximant=approximant,
        get_match_function=get_match,

    )

    # ==================================================
    # Stage 1: Parallel random search
    # ==================================================

    print(
        f"\n[{code}] ({approximant}) Starting random search "
        f"with {n_trials} candidates.",
        flush=True
    )

    random_mismatches = Parallel(
        n_jobs=min(n_jobs, n_trials)
    )(
        delayed(_evaluate_one)(
            candidate,
            **objective_args
        )
        for candidate in candidates
    )

    random_mismatches = np.asarray(
        random_mismatches,
        dtype=float
    )

    valid = np.isfinite(random_mismatches)

    if not np.any(valid):

        raise RuntimeError(
            f"All {n_trials} random waveform evaluations "
            f"failed for {code} ({approximant})."
        )

    # ==================================================
    # Stage 2: Select best starting points
    # ==================================================

    valid_indices = np.where(valid)[0]

    best_indices = valid_indices[
        np.argsort(random_mismatches[valid_indices])
    ][:n_starts]

    initial_guesses = candidates[best_indices]

    print(
        f"[{code}] Random search completed. "
        f"Best initial mismatch = "
        f"{random_mismatches[best_indices[0]]:.6e}",
        flush=True
    )

    print(
        f"[{code}] Starting {len(initial_guesses)} "
        f"parallel Nelder-Mead optimizations.",
        flush=True
    )

    # ==================================================
    # Stage 3: Parallel Nelder-Mead optimization
    # ==================================================

    results = Parallel(
        n_jobs=min(n_jobs, len(initial_guesses))
    )(
        delayed(_run_nelder_mead)(
            initial_guess,
            bounds,
            objective_args,
            #maxiter,
            #xatol,
            #fatol,
        )
        for initial_guess in initial_guesses
    )

    # ==================================================
    # Stage 4: Select best result
    # ==================================================

    valid_results = [

        result for result in results

        if np.isfinite(result.fun)

    ]

    if not valid_results:

        raise RuntimeError(
            f"All Nelder-Mead optimizations failed for {code} "
            f"({approximant})."
        )

    best_result = min(
        valid_results,
        key=lambda result: result.fun
    )

    optimal_pair = _unpack(best_result.x, approximant)

    minimum_mismatch = float(best_result.fun)

    # ==================================================
    # Print optimization summary
    # ==================================================

    print(
        f"\n[{code}] Optimization completed ({approximant}):",
        flush=True
    )

    if approximant == DALI:
        print(f"  Eccentricity = {optimal_pair[0]:.8f}", flush=True)
        print(f"  Anomaly      = {optimal_pair[1]:.8f}", flush=True)

    print(
        f"  Frequency    = {optimal_pair[2]:.8f} Hz",
        flush=True
    )

    print(
        f"  Mismatch     = {minimum_mismatch:.8e}",
        flush=True
    )

    print(
        f"  Successful Nelder-Mead runs = "
        f"{len(valid_results)}/{len(initial_guesses)}",
        flush=True
    )

    return optimal_pair, minimum_mismatch
