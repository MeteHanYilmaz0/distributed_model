import copy

import pytest

from dmodel.config import ConfigError, RunConfig, load_config, parse_config, parse_host_port

EXAMPLE = "examples/tiny_gpt/run.toml"


def base():
    return {
        "run": {"name": "t", "steps": 3},
        "model": {"spec": "examples.tiny_gpt.model:spec"},
        "data": {"fn": "examples.tiny_gpt.data:batches"},
        "training": {"global_batch": 8, "micro_batches": 2, "lr": 0.01},
        "cluster": {"expected_workers": 2},
    }


def with_(path, value):
    data = copy.deepcopy(base())
    section, key = path.split(".")
    data.setdefault(section, {})[key] = value
    return data


def test_example_config_loads_with_defaults_filled_in():
    cfg = load_config(EXAMPLE)
    assert cfg.run.name == "tiny-gpt" and cfg.cluster.expected_workers == 3
    assert cfg.training.schedule == "1f1b" and cfg.partition.strategy == "equal_params"
    assert cfg.cluster.token_env == "DMODEL_TOKEN" and cfg.cluster.heartbeat_timeout == 10.0
    assert cfg.checkpoint.every_steps == 0 and cfg.checkpoint.dir == "checkpoints"


def test_to_dict_from_dict_round_trip():
    cfg = load_config(EXAMPLE)
    assert RunConfig.from_dict(cfg.to_dict()) == cfg


def test_integer_learning_rate_is_accepted_as_float():
    assert parse_config(with_("training.lr", 1)).training.lr == 1.0


@pytest.mark.parametrize(
    "data, message",
    [
        ({**base(), "extra": {}}, "unknown sections"),
        (with_("training.lr_rate", 0.1), "unknown keys"),
        ({k: v for k, v in base().items() if k != "data"}, r"\[data\] is required"),
        (with_("run.steps", "10"), "run.steps must be int"),
        (with_("run.steps", True), "run.steps must be int"),
        (with_("run.steps", 0), "run.steps must be >= 1"),
        (with_("training.micro_batches", 3), "divisible"),
        (with_("training.schedule", "zero-bubble"), "training.schedule"),
        (with_("training.optimizer", "lion"), "training.optimizer"),
        (with_("training.lr_schedule", "step"), "training.lr_schedule"),
        (with_("training.max_grad_norm", -1.0), "max_grad_norm"),
        (with_("partition.strategy", "manual"), "needs partition.boundaries"),
        (with_("partition.worker_order", ["a"]), "exactly cluster.expected_workers"),
        (with_("cluster.coordinator", "localhost"), "host:port"),
        (with_("model.spec", "examples.tiny_gpt.model.spec"), "package.module:attribute"),
        (with_("training.lr", float("nan")), "finite"),
        (with_("training.recv_timeout", float("inf")), "finite"),
        (with_("partition.worker_order", ["a", "a"]), "more than once"),
        (with_("partition.boundaries", [0, 2, 6]), "only apply to"),
        (with_("cluster.heartbeat_timeout", 0.0), "heartbeat_timeout"),
        (with_("checkpoint.every_steps", -1), "every_steps"),
    ],
)
def test_invalid_configs_are_rejected_with_a_clear_message(data, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_missing_required_key_is_named():
    data = base()
    del data["training"]["lr"]
    with pytest.raises(ConfigError, match="training.lr is required"):
        parse_config(data)


def test_missing_file_and_bad_toml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("[run\nname = 1\n")
    with pytest.raises(ConfigError, match="bad.toml"):
        load_config(bad)


def test_parse_host_port():
    assert parse_host_port("10.0.0.5:29500") == ("10.0.0.5", 29500)
    for bad in ("10.0.0.5", ":1", "h:x", "h:70000"):
        with pytest.raises(ConfigError):
            parse_host_port(bad)
