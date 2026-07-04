"""Validate LLaMA-Factory training config and dataset metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - fallback used in minimal local envs
    yaml = None


class ConfigValidationError(ValueError):
    """Raised when config validation fails."""


REQUIRED_TRAIN_KEYS = {
    "model_name_or_path",
    "stage",
    "finetuning_type",
    "dataset_dir",
    "dataset",
    "template",
    "output_dir",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
}


def load_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text()
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = _load_flat_yaml(text)
    if not isinstance(data, dict):
        raise ConfigValidationError(f"{path}: expected YAML mapping")
    return data


def _load_flat_yaml(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not value:
            continue
        if value.lower() in {"true", "false"}:
            parsed: Any = value.lower() == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value.strip('"').strip("'")
        data[key] = parsed
    return data


def validate_training_config(config: dict[str, Any]) -> None:
    missing = sorted(REQUIRED_TRAIN_KEYS - set(config))
    if missing:
        raise ConfigValidationError(f"missing required training keys: {missing}")

    if config["stage"] != "sft":
        raise ConfigValidationError("stage must be 'sft' for this project")
    if config["finetuning_type"] != "lora":
        raise ConfigValidationError("finetuning_type must be 'lora'")
    if int(config.get("lora_rank", 0)) <= 0:
        raise ConfigValidationError("lora_rank must be positive")
    if int(config.get("quantization_bit", 0)) not in {0, 4, 8}:
        raise ConfigValidationError("quantization_bit must be 0, 4, or 8")
    if float(config["learning_rate"]) <= 0:
        raise ConfigValidationError("learning_rate must be positive")
    if int(config["per_device_train_batch_size"]) <= 0:
        raise ConfigValidationError("per_device_train_batch_size must be positive")
    if int(config["gradient_accumulation_steps"]) <= 0:
        raise ConfigValidationError("gradient_accumulation_steps must be positive")


def validate_dataset_info(path: str | Path, dataset_name: str) -> None:
    data = json.loads(Path(path).read_text())
    if dataset_name not in data:
        raise ConfigValidationError(f"dataset_info missing dataset: {dataset_name}")

    entry = data[dataset_name]
    columns = entry.get("columns", {})
    required_columns = {"prompt", "response"}
    missing = sorted(required_columns - set(columns))
    if missing:
        raise ConfigValidationError(f"{dataset_name}: missing columns: {missing}")
    if entry.get("formatting") not in {"alpaca", "sharegpt"}:
        raise ConfigValidationError(f"{dataset_name}: unsupported formatting")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate training config and dataset_info.")
    parser.add_argument("--config", default="configs/qwen_4b_optimized.yaml")
    parser.add_argument("--dataset-info", default="data/dataset_info.json")
    args = parser.parse_args()

    config = load_yaml(args.config)
    validate_training_config(config)
    validate_dataset_info(args.dataset_info, config["dataset"])
    print(f"Config OK: {args.config} | dataset={config['dataset']}")


if __name__ == "__main__":
    main()
