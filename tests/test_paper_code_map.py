from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import baselines, regime, robust, selection, targets


REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DOC = REPO_ROOT / "docs" / "research" / "phase2a_literature_and_code_map.md"


def _synthetic_returns(n_obs: int = 180, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    factors = rng.normal(0.0004, 0.009, size=(n_obs, 1))
    loadings = np.array([[1.1, 0.8, 0.3, -0.2]])
    idiosyncratic = rng.normal(
        loc=[0.0003, 0.00015, 0.00005, 0.00002],
        scale=[0.006, 0.005, 0.004, 0.003],
        size=(n_obs, 4),
    )
    data = factors @ loadings + idiosyncratic
    dates = pd.bdate_range("2021-01-04", periods=n_obs)
    return pd.DataFrame(data, index=dates, columns=["EQ_US", "EQ_INTL", "CREDIT", "BOND"])


def test_all_cited_paper_symbols_exist_and_hsieh_not_implemented() -> None:
    # Markowitz (1952)
    assert callable(baselines.solve_mean_variance)
    assert callable(baselines.solve_min_variance)

    # Mohajerin Esfahani & Kuhn (2018) proxy
    assert callable(robust.solve_wasserstein_proxy_min_var)
    assert callable(robust._build_wasserstein_proxy_dpp_program)

    # Blanchet, Chen & Zhou (2022) DRMV
    assert callable(robust.solve_drmv_regularized_min_variance)
    assert callable(targets.build_alpha_bar)
    assert callable(targets.build_alpha_bar_paper_reference)
    assert callable(targets.build_delta_grid_paper_reference)
    assert callable(selection.tune_drmv_regularized_min_variance)

    # Costa & Kwon (2020) regime conditioning
    assert callable(regime.estimate_mixture_regime_probabilities)
    assert callable(regime.fit_two_state_hmm)
    assert callable(regime.estimate_regime_conditioned_mean)
    assert callable(regime.estimate_regime_conditioned_covariance)
    assert callable(regime._combine_regime_state_inputs)
    assert callable(selection.prepare_regime_conditioned_inputs)
    assert callable(selection.build_regime_search_overrides)
    assert callable(targets.build_regime_conditioned_target_params)

    # Li (2023, arXiv:2302.13979) Wasserstein-Kelly
    assert callable(robust.solve_log_return_growth_proxy)
    assert callable(robust.solve_wasserstein_kelly_exact_p2)

    # Hsieh (2024, EJOR) polyhedral supporting-hyperplane log-optimal solver is NOT implemented in src/
    src_text = "\n".join(p.read_text(encoding="utf-8") for p in (REPO_ROOT / "src").glob("*.py"))
    assert "hsieh" not in src_text.lower()
    assert "supporting_hyperplane" not in src_text.lower()


def test_markowitz_mean_variance_risk_aversion_monotonicity() -> None:
    returns = _synthetic_returns()
    mu = baselines.estimate_expected_returns(returns)
    cov = baselines.estimate_covariance(returns, method="sample")

    aggressive = baselines.solve_mean_variance(
        covariance=cov, assets=returns.columns, mu=mu, risk_aversion=2.0, bounds=(0.0, 0.50)
    )
    conservative = baselines.solve_mean_variance(
        covariance=cov, assets=returns.columns, mu=mu, risk_aversion=20.0, bounds=(0.0, 0.50)
    )
    min_var = baselines.solve_min_variance(covariance=cov, assets=returns.columns, bounds=(0.0, 0.50))

    for res in (aggressive, conservative, min_var):
        assert np.isclose(res["weights"].sum(), 1.0, atol=1e-6)
        assert (res["weights"] >= -1e-8).all()
        assert (res["weights"] <= 0.50 + 1e-4).all()

    assert min_var["forecast_vol"] <= conservative["forecast_vol"] + 1e-4
    assert conservative["forecast_vol"] <= aggressive["forecast_vol"] + 1e-4


def test_wasserstein_proxy_zero_radius_reduction_and_mean_only_penalty() -> None:
    returns = _synthetic_returns()
    cov = baselines.estimate_covariance(returns, method="sample")
    mu = baselines.estimate_expected_returns(returns)
    target_return = float(mu.mean() * 0.5)

    # DPP program compliance
    cov_factor = robust._matrix_square_root(cov)
    dpp_prog = robust._build_wasserstein_proxy_dpp_program(cov_factor, lower_bound=0.0, upper_bound=0.50)
    assert dpp_prog.problem.is_dpp()

    # Zero-radius hard-constraint reduction matches empirical target-return min-variance (under identical solver)
    baseline = baselines.solve_min_variance(
        covariance=cov, assets=returns.columns, mu=mu, target_return=target_return, bounds=(0.0, 0.50), solver="ECOS"
    )
    proxy_zero = robust.solve_wasserstein_proxy_min_var(
        train_returns=returns,
        epsilon=0.0,
        target_return=target_return,
        mean_returns=mu,
        covariance=cov,
        bounds=(0.0, 0.50),
        allow_slack=False,
        solver="ECOS",
    )
    assert np.allclose(proxy_zero["weights"].to_numpy(), baseline["weights"].to_numpy(), atol=1e-7)
    assert proxy_zero["slack_used"] == 0.0

    # Positive radius applies mean-only epsilon * ||w||_2 worst-case return penalty
    eps = 0.002
    proxy_pos = robust.solve_wasserstein_proxy_min_var(
        train_returns=returns,
        epsilon=eps,
        target_return=target_return,
        mean_returns=mu,
        covariance=cov,
        bounds=(0.0, 0.50),
        allow_slack=True,
    )
    w_vec = proxy_pos["weights"].to_numpy()
    expected_worst_case = float(mu @ proxy_pos["weights"] - eps * np.linalg.norm(w_vec, ord=2))
    assert np.isclose(proxy_pos["worst_case_return"], expected_worst_case, atol=1e-8)


def test_drmv_root_variance_p_norm_objective_and_delta_grid_scaling() -> None:
    returns = _synthetic_returns()
    mu = baselines.estimate_expected_returns(returns)
    cov = baselines.estimate_covariance(returns, method="ledoit_wolf")

    # Root-variance + sqrt(delta) * ||w||_p objective identity and monotonicity in delta
    deltas = [0.0, 1e-4, 1e-3, 1e-2]
    objectives: list[float] = []
    for delta in deltas:
        res = robust.solve_drmv_regularized_min_variance(
            mean_returns=mu,
            covariance=cov,
            delta=delta,
            alpha_bar=-1.0,  # non-binding hurdle isolates objective monotonicity
            p_norm=2,
            lower_bound=0.0,
            upper_bound=0.50,
            turnover_penalty=0.0,
            allow_slack=False,
        )
        assert not res["fallback_used"]
        w_vec = res["weights"].to_numpy()
        recomputed_obj = float(np.sqrt(w_vec @ cov @ w_vec) + np.sqrt(delta) * np.linalg.norm(w_vec, ord=2))
        assert np.isclose(res["objective_value"], recomputed_obj, atol=1e-4)
        objectives.append(res["objective_value"])

    assert all(objectives[i] <= objectives[i + 1] + 1e-5 for i in range(len(objectives) - 1))
    assert objectives[-1] > objectives[0]

    # Blanchet-Chen-Zhou (2022) n^{-1/2} radius scaling => delta scales as 1/n
    grid_n100 = targets.build_delta_grid_paper_reference(
        sample_size=100, base_grid=None, scale=1.0, multipliers=[0.5, 1.0], minimum_delta=1e-9
    )
    grid_n400 = targets.build_delta_grid_paper_reference(
        sample_size=400, base_grid=None, scale=1.0, multipliers=[0.5, 1.0], minimum_delta=1e-9
    )
    # Expected non-zero entries: (0.5/sqrt(n))^2 and (1.0/sqrt(n))^2 => exact 4x ratio
    assert np.isclose(grid_n100[-1], 1.0 / 100.0, rtol=1e-9)
    assert np.isclose(grid_n400[-1], 1.0 / 400.0, rtol=1e-9)
    assert np.isclose(grid_n100[-1] / grid_n400[-1], 4.0, rtol=1e-9)

    # Paper-reference alpha_bar rule: rho - c * sqrt(delta) * ||phi||_p
    alpha_bar, label = targets.build_alpha_bar_paper_reference(rho=0.001, delta=0.0004, phi_norm_proxy=0.5, c=1.5)
    assert label == "paper_reference"
    assert np.isclose(alpha_bar, 0.001 - 1.5 * 0.02 * 0.5, atol=1e-12)


def test_regime_mixture_law_of_total_covariance_and_target_scaling() -> None:
    cols = pd.Index(["A", "B"])
    aligned_returns = pd.DataFrame(np.zeros((5, 2)), columns=cols)
    mu_0 = pd.Series([0.02, -0.01], index=cols)
    mu_1 = pd.Series([-0.02, 0.03], index=cols)
    cov_0 = np.array([[0.04, 0.005], [0.005, 0.02]])
    cov_1 = np.array([[0.09, 0.01], [0.01, 0.05]])
    probs = pd.Series({"regime_0_prob": 0.4, "regime_1_prob": 0.6})

    mix_mean, mix_cov = regime._combine_regime_state_inputs(
        aligned_returns=aligned_returns,
        state_means={"regime_0_prob": mu_0, "regime_1_prob": mu_1},
        state_covariances={"regime_0_prob": cov_0, "regime_1_prob": cov_1},
        latest_probabilities=probs,
    )

    expected_mean = 0.4 * mu_0.to_numpy() + 0.6 * mu_1.to_numpy()
    within_cov = 0.4 * cov_0 + 0.6 * cov_1
    gap_0 = mu_0.to_numpy() - expected_mean
    gap_1 = mu_1.to_numpy() - expected_mean
    between_cov = 0.4 * np.outer(gap_0, gap_0) + 0.6 * np.outer(gap_1, gap_1)
    expected_total_cov = within_cov + between_cov

    assert np.allclose(mix_mean.to_numpy(), expected_mean, atol=1e-12)
    assert np.allclose(mix_cov, expected_total_cov, atol=1e-7)
    # Between-regime mean dispersion strictly increases total variance along (mu_0 - mu_1)
    diff = mu_0.to_numpy() - mu_1.to_numpy()
    assert float(diff @ mix_cov @ diff) > float(diff @ within_cov @ diff)

    # Regime-conditioned target parameter adjustments: higher stress => lower rho, higher delta
    calm_params = targets.build_regime_conditioned_target_params(
        rho=0.001, delta=0.001, stressed_probability=0.0, stressed_target_scale=0.80, stressed_delta_scale=1.50
    )
    stress_params = targets.build_regime_conditioned_target_params(
        rho=0.001, delta=0.001, stressed_probability=1.0, stressed_target_scale=0.80, stressed_delta_scale=1.50
    )
    assert stress_params["rho"] < calm_params["rho"]
    assert stress_params["delta"] > calm_params["delta"]


def test_wasserstein_kelly_exact_p2_simplex_and_diversification() -> None:
    returns = _synthetic_returns(n_obs=45, seed=21)
    log_returns = np.log1p(returns)

    res_small = robust.solve_wasserstein_kelly_exact_p2(
        log_returns=log_returns, epsilon=1e-4, bounds=(0.0, 0.60)
    )
    res_large = robust.solve_wasserstein_kelly_exact_p2(
        log_returns=log_returns, epsilon=0.05, bounds=(0.0, 0.60)
    )

    for res in (res_small, res_large):
        assert res["model_form"] == "wasserstein_kelly_exact_p2"
        assert np.isclose(res["weights"].sum(), 1.0, atol=1e-5)
        assert (res["weights"] >= -1e-7).all()
        assert (res["weights"] <= 0.60 + 1e-4).all()
        assert float(res["lambda_value"]) >= 1e-8
        assert np.isfinite(float(res["sample_average_log_wealth"]))

    # Larger Wasserstein radius should not concentrate more than near-zero radius (converges toward 1/N)
    assert float(res_large["effective_n"]) >= float(res_small["effective_n"]) - 1e-2


def test_phase2a_doc_maps_all_six_cited_papers_and_approximations() -> None:
    assert RESEARCH_DOC.exists(), f"Missing deliverable: {RESEARCH_DOC}"
    text = RESEARCH_DOC.read_text(encoding="utf-8")

    required_papers_and_symbols = [
        "Markowitz (1952)",
        "solve_mean_variance",
        "solve_min_variance",
        "Mohajerin Esfahani",
        "Kuhn (2018)",
        "solve_wasserstein_proxy_min_var",
        "_build_wasserstein_proxy_dpp_program",
        "Blanchet, Chen",
        "Zhou (2022)",
        "solve_drmv_regularized_min_variance",
        "build_alpha_bar_paper_reference",
        "build_delta_grid_paper_reference",
        "tune_drmv_regularized_min_variance",
        "Costa & Kwon (2020)",
        "estimate_mixture_regime_probabilities",
        "fit_two_state_hmm",
        "_combine_regime_state_inputs",
        "prepare_regime_conditioned_inputs",
        "build_regime_search_overrides",
        "build_regime_conditioned_target_params",
        "2302.13979",
        "solve_log_return_growth_proxy",
        "solve_wasserstein_kelly_exact_p2",
        "Hsieh (2024)",
        "not implemented",
    ]
    for token in required_papers_and_symbols:
        assert token.lower() in text.lower(), f"Expected '{token}' in {RESEARCH_DOC}"


def test_phase2a_doc_synthesizes_online_empirical_literature_and_access_gaps() -> None:
    text = RESEARCH_DOC.read_text(encoding="utf-8")

    required_online_refs = [
        "DeMiguel",
        "2009",
        "Ledoit & Wolf (2004)",
        "Moskowitz",
        "2012",
        "Moreira & Muir (2017)",
        "Cederburg",
        "2020",
        "Koijen",
        "2018",
        "Bailey",
        "2014",
        "Arnott",
        "2019",
        "Politis & Romano (1994)",
    ]
    for token in required_online_refs:
        assert token.lower() in text.lower(), f"Missing online reference '{token}' in {RESEARCH_DOC}"

    required_structure = [
        "## 2. Online Empirical",
        "Instruments",
        "Sample Period",
        "Costs",
        "Transferability",
        "Access-Gap Log",
        "paywalled",
    ]
    for token in required_structure:
        assert token.lower() in text.lower(), f"Missing required synthesis element '{token}' in {RESEARCH_DOC}"


def test_phase2a_doc_contains_phase3_candidate_go_no_go_matrix() -> None:
    text = RESEARCH_DOC.read_text(encoding="utf-8")

    required_matrix_tokens = [
        "Phase 3 Candidate Go/No-Go Matrix",
        "12-month long-only ETF trend",
        "Ledoit-Wolf covariance shrinkage",
        "volatility targeting",
        "cross-asset carry",
        "Wasserstein-Kelly",
        "GO",
        "NO-GO",
    ]
    for token in required_matrix_tokens:
        assert token.lower() in text.lower(), f"Missing Phase 3 matrix token '{token}' in {RESEARCH_DOC}"
