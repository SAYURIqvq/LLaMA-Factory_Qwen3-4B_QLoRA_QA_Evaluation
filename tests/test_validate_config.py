import json

import pytest

from validate_config import (
    ConfigValidationError,
    validate_dataset_info,
    validate_training_config,
)


def minimal_config():
    return {
        "model_name_or_path": "Qwen/Qwen3-4B",
        "stage": "sft",
        "finetuning_type": "lora",
        "dataset_dir": "data",
        "dataset": "med_sft",
        "template": "qwen",
        "output_dir": "results/training/qwen3-4b-med-qlora",
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 2e-5,
        "lora_rank": 16,
        "quantization_bit": 4,
    }


def test_training_config_accepts_valid_project_config():
    validate_training_config(minimal_config())


def test_training_config_rejects_missing_required_key():
    config = minimal_config()
    config.pop("dataset")

    with pytest.raises(ConfigValidationError):
        validate_training_config(config)


def test_training_config_rejects_invalid_quantization():
    config = minimal_config()
    config["quantization_bit"] = 3

    with pytest.raises(ConfigValidationError):
        validate_training_config(config)


def test_dataset_info_validation(tmp_path):
    path = tmp_path / "dataset_info.json"
    path.write_text(json.dumps({
        "med_sft": {
            "file_name": "train/med_sft/huatuo26m-lite.jsonl",
            "formatting": "alpaca",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
            },
        }
    }))

    validate_dataset_info(path, "med_sft")


def test_dataset_info_rejects_missing_response_column(tmp_path):
    path = tmp_path / "dataset_info.json"
    path.write_text(json.dumps({
        "med_sft": {
            "file_name": "train/med_sft/huatuo26m-lite.jsonl",
            "formatting": "alpaca",
            "columns": {"prompt": "instruction"},
        }
    }))

    with pytest.raises(ConfigValidationError):
        validate_dataset_info(path, "med_sft")
