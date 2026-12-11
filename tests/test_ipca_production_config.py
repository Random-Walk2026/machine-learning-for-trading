from pathlib import Path

import yaml

CASE_STUDIES = (
    "etfs",
    "sp500_equity_option_analytics",
    "us_equities_panel",
    "us_firm_characteristics",
)
ITERATION_BUDGETS = {
    # 这里的迭代上限低于相邻配置，因为它取自实测，而非沿用现成值：ETF 的八个折各经 53 到 110 次交替迭代后收敛，因此 1000 次的上限约为最慢一折所需次数的九倍。同时，按每次迭代 ~0.76s 计算，即使某一折迟迟不收敛，也只会耗时约 13 分钟。依据见 `git log -1 140b536c`。
    "etfs": 1000,
    "sp500_equity_option_analytics": 10000,
    "us_equities_panel": 10000,
    "us_firm_characteristics": 10000,
}


def test_production_ipca_uses_the_measured_convergent_solver_contract() -> None:
    for case_study in CASE_STUDIES:
        setup_path = Path("case_studies") / case_study / "config" / "setup.yaml"
        setup = yaml.safe_load(setup_path.read_text())
        config = setup["modeling"]["latent_factors"]["model_kwargs"]["ipca"]

        assert int(config["max_iter"]) == ITERATION_BUDGETS[case_study], case_study
        assert float(config["factor_ridge"]) == 0.01, case_study
        assert float(config["gamma_ridge"]) == 0.01, case_study
