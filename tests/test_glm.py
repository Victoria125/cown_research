import numpy as np
import pandas as pd

from src.glm import fit_with_background, fit_without_background
from src.weekly import WINDOW_DAYS


def simulate(beta, lambda0, n=40_000, seed=0):
    """Semanas em risco com casos sorteados pelo próprio modelo."""
    rng = np.random.default_rng(seed)
    exp = rng.lognormal(mean=3, sigma=1.5, size=n)
    p = 1 - np.exp(-(lambda0 * WINDOW_DAYS + beta * exp))
    return pd.DataFrame({"C": (rng.random(n) < p).astype(int), "exp": exp})


def test_without_background_recovers_beta():
    fit = fit_without_background(simulate(beta=2e-4, lambda0=0))
    assert fit["beta_low"] < 2e-4 < fit["beta_high"]


def test_with_background_recovers_both_rates():
    fit = fit_with_background(simulate(beta=2e-4, lambda0=1e-3))
    assert fit["beta_low"] < 2e-4 < fit["beta_high"]
    assert abs(fit["lambda0"] - 1e-3) / 1e-3 < 0.3
    assert fit["p_exposure"] < 0.001


def test_exposure_without_effect_is_not_significant():
    fit = fit_with_background(simulate(beta=0, lambda0=1e-3))
    assert fit["beta_low"] == 0
    assert fit["p_exposure"] > 0.05


def simulate_legs(beta, lambda0, n=30_000, seed=1):
    """Semanas com 1 ou 2 patas em risco; cada pata adoece com a mesma probabilidade da vaca."""
    rng = np.random.default_rng(seed)
    exp = rng.lognormal(mean=3, sigma=1.5, size=n)
    legs = rng.integers(1, 3, size=n)
    p = 1 - np.exp(-(lambda0 * WINDOW_DAYS + beta * exp))
    return pd.DataFrame({"Ct": rng.binomial(legs, p), "legs_at_risk": legs, "exp": exp})


def test_leg_model_recovers_both_rates():
    fit = fit_with_background(simulate_legs(beta=2e-4, lambda0=1e-3), unit="leg")
    assert fit["beta_low"] < 2e-4 < fit["beta_high"]
    assert abs(fit["lambda0"] - 1e-3) / 1e-3 < 0.3
    assert fit["cases"] > 0 and fit["unit"] == "leg"


def test_leg_model_with_one_leg_each_equals_cow_model():
    weeks = simulate(beta=2e-4, lambda0=1e-3)
    legs = weeks.assign(Ct=weeks["C"], legs_at_risk=1)
    cow, leg = fit_with_background(weeks), fit_with_background(legs, unit="leg")
    assert np.isclose(cow["loglik"], leg["loglik"]) and np.isclose(cow["beta"], leg["beta"], rtol=1e-4)


def test_without_background_handles_tiny_exposures():
    weeks = simulate(beta=2e-4, lambda0=0)
    weeks.loc[:50, "exp"] = 1e-300
    fit = fit_without_background(weeks)
    assert np.isfinite(fit["loglik"]) and fit["beta"] > 0
