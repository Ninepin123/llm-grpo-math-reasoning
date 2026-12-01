"""Unit tests for config loading and validation (offline, CPU, no downloads)."""

from pathlib import Path

import pytest
import yaml

from grpo_math.config import PipelineConfig, config_paths, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _minimal_raw() -> dict:
    return {
        "run_name": "test-run",
        "model": {"name": "Qwen/Qwen2.5-0.5B-Instruct"},
        "sft": {"n_train": 8},
        "grpo": {
            "num_generations": 4,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 2,  # generation batch 8, divisible by 4
        },
    }


class TestEveryShippedConfigLoads:
    def test_all_yaml_files_load(self):
        files = sorted(CONFIG_DIR.glob("*.yaml"))
        assert files, f"No configs found under {CONFIG_DIR}"
        for path in files:
            cfg = load_config(path)
            assert cfg.run_name
            assert cfg.grpo.num_generations >= 2

    def test_configs_are_valid_yaml_mappings(self):
        for path in sorted(CONFIG_DIR.glob("*.yaml")):
            with open(path, encoding="utf-8") as fh:
                assert isinstance(yaml.safe_load(fh), dict)


class TestUnknownKeys:
    def test_unknown_top_level_key_raises(self):
        raw = _minimal_raw() | {"timestep": 42}
        with pytest.raises(ValueError, match="timestep"):
            PipelineConfig.from_dict(raw)

    def test_unknown_section_key_raises(self):
        raw = _minimal_raw()
        raw["sft"] = raw["sft"] | {"lr": 1e-4}
        with pytest.raises(ValueError, match="lr"):
            PipelineConfig.from_dict(raw)

    def test_unknown_model_key_raises(self):
        raw = _minimal_raw()
        raw["model"] = raw["model"] | {"size": "small"}
        with pytest.raises(ValueError, match="size"):
            PipelineConfig.from_dict(raw)


class TestDivisibilityValidation:
    def test_bad_batch_combination_raises(self):
        raw = _minimal_raw()
        raw["grpo"] = raw["grpo"] | {
            "per_device_train_batch_size": 3,
            "gradient_accumulation_steps": 1,  # generation batch 3, not divisible by 4
        }
        with pytest.raises(ValueError, match="divisible by num_generations"):
            PipelineConfig.from_dict(raw)

    def test_bad_generation_batch_size_raises(self):
        raw = _minimal_raw()
        raw["grpo"] = raw["grpo"] | {
            "num_generations": 8,
            "generation_batch_size": 12,  # 12 % 4 (train batch) == 0 but 12 % 8 != 0
        }
        with pytest.raises(ValueError, match="divisible by num_generations"):
            PipelineConfig.from_dict(raw)

    def test_generation_batch_not_multiple_of_train_batch_raises(self):
        raw = _minimal_raw()
        raw["grpo"] = raw["grpo"] | {
            "generation_batch_size": 18,  # 18 % 4(per-device) != 0
        }
        with pytest.raises(ValueError, match="generation_batch_size"):
            PipelineConfig.from_dict(raw)

    def test_num_generations_below_two_raises(self):
        raw = _minimal_raw()
        raw["grpo"] = raw["grpo"] | {"num_generations": 1}
        with pytest.raises(ValueError, match="num_generations"):
            PipelineConfig.from_dict(raw)

    def test_valid_combination_passes(self):
        raw = _minimal_raw()
        raw["grpo"] = raw["grpo"] | {"generation_batch_size": 16}
        cfg = PipelineConfig.from_dict(raw)
        assert cfg.grpo.generation_batch_size == 16


class TestOtherValidation:
    def test_bad_init_from_raises(self):
        raw = _minimal_raw()
        raw["grpo"] = raw["grpo"] | {"init_from": "dpo"}
        with pytest.raises(ValueError, match="init_from"):
            PipelineConfig.from_dict(raw)

    def test_bad_dtype_raises(self):
        raw = _minimal_raw()
        raw["model"] = raw["model"] | {"dtype": "int4"}
        with pytest.raises(ValueError, match="dtype"):
            PipelineConfig.from_dict(raw)

    def test_wrong_reward_weight_count_raises(self):
        raw = _minimal_raw()
        raw["grpo"] = raw["grpo"] | {"reward_weights": [1.0, 0.5]}
        with pytest.raises(ValueError, match="reward_weights"):
            PipelineConfig.from_dict(raw)


class TestDefaultsAndPaths:
    def test_defaults_applied_for_missing_sections(self):
        cfg = PipelineConfig.from_dict({"run_name": "minimal"})
        assert cfg.seed == 42
        assert cfg.model.name == "Qwen/Qwen2.5-0.5B-Instruct"
        assert cfg.eval.n_test == 500

    def test_paths_resolve_under_run_name(self, tmp_path):
        cfg = PipelineConfig.from_dict(_minimal_raw())
        paths = config_paths(cfg, base_dir=tmp_path)
        assert paths.output_dir == tmp_path / "outputs" / "test-run"
        assert paths.reports_dir == tmp_path / "reports" / "test-run"
        assert paths.sft_adapter.name == "sft_adapter"
        assert paths.metrics("base").name == "metrics_base.json"
