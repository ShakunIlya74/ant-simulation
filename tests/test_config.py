from ant_agents.config import default_config_path, load_config


def test_load_default_config() -> None:
    config = load_config(default_config_path())
    assert config.world.width > 4
    assert config.world.height > 4
    expected_comm_eff = (
        config.experiment.sweep_comm_eff[0]
        if config.experiment.sweep_comm_eff
        else config.communication.comm_eff
    )
    expected_colony_priority = (
        config.experiment.sweep_colony_priority[0]
        if config.experiment.sweep_colony_priority
        else config.decision.colony_priority
    )
    assert config.communication.comm_eff == expected_comm_eff
    assert config.decision.colony_priority == expected_colony_priority
    assert config.colony.worker_reproduction_mode == "edge_case"


def test_load_config_uses_first_sweep_values_as_active_defaults(tmp_path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
[communication]
comm_eff = 0.33

[decision]
colony_priority = 0.44

[experiment]
sweep_comm_eff = [0.9, 0.2]
sweep_colony_priority = [0.7, 0.1]
""".strip(),
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.communication.comm_eff == 0.9
    assert config.decision.colony_priority == 0.7
