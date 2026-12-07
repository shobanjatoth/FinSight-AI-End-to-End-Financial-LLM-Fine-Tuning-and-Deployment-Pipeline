"""
Configuration management for the LLM fine-tuning pipeline.
Supports loading from YAML, environment variables, and CLI overrides.
"""

from __future__ import annotations
import os
import yaml
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


@dataclass
class ProjectConfig:
    name: str = "finqa-forge"
    experiment_name: str = "qwen2.5-1.5b-finqa-v1"
    seed: int = 42
    output_dir: str = "./outputs/qwen2.5-1.5b-finqa"
    logging_dir: str = "./outputs/logs"
    device_map: str = "auto"


@dataclass
class DataConfig:
    raw_seed_path: str = "./data/raw/seed_financial_data.jsonl"
    gold_validation_path: str = "./data/raw/gold_validation_set.jsonl"
    synthetic_output_path: str = "./data/synthetic/generated_finqa.jsonl"
    processed_dir: str = "./data/processed"
    train_path: str = "./data/processed/train.jsonl"
    val_path: str = "./data/processed/val.jsonl"
    test_path: str = "./data/processed/test.jsonl"
    split_ratios: List[float] = field(default_factory=lambda: [0.80, 0.10, 0.10])
    synthetic_sample_count: int = 150
    max_seq_length: int = 1024
    dedup_jaccard_threshold: float = 0.85
    min_prompt_words: int = 5
    min_response_words: int = 15


@dataclass
class ModelConfig:
    base_model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    torch_dtype: str = "bfloat16" # float16, bfloat16, float32
    trust_remote_code: bool = True
    attn_implementation: str = "sdpa" # eager, sdpa, flash_attention_2
    use_cache: bool = False


@dataclass
class QuantizationConfig:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    load_in_8bit: bool = False


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TrainingConfig:
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    fp16: bool = False
    bf16: bool = True
    logging_steps: int = 10
    eval_strategy: str = "steps"
    eval_steps: int = 50
    save_strategy: str = "steps"
    save_steps: int = 50
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])
    gradient_checkpointing: bool = True


@dataclass
class BenchmarkThresholds:
    min_rouge_l: float = 0.40
    min_numerical_accuracy: float = 0.85
    min_disclaimer_presence: float = 0.95
    min_format_adherence: float = 0.90


@dataclass
class EvaluationConfig:
    batch_size: int = 4
    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9
    metrics: List[str] = field(
        default_factory=lambda: [
            "rouge",
            "bleu",
            "numerical_accuracy",
            "format_adherence",
            "disclaimer_presence",
        ]
    )
    benchmark_thresholds: BenchmarkThresholds = field(default_factory=BenchmarkThresholds)


@dataclass
class ServingConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    model_dir: str = "./outputs/merged_model"
    device: str = "auto"
    max_concurrent_requests: int = 16
    api_key: str = "finqa-secret-key-prod"
    allowed_origins: List[str] = field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://127.0.0.1:3000",
        ]
    )


@dataclass
class DPOConfig:
    beta: float = 0.1
    loss_type: str = "sigmoid"
    max_length: int = 1024
    max_prompt_length: int = 512
    max_target_length: int = 512
    learning_rate: float = 5.0e-7
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    dpo_dataset_path: str = "./data/processed/dpo_preference_pairs.jsonl"


@dataclass
class PipelineConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
        with open(yaml_path, "r", encoding="utf-8") as f:
            raw_dict = yaml.safe_load(f) or {}

        config = cls()
        if "project" in raw_dict:
            config.project = ProjectConfig(**raw_dict["project"])
        if "data" in raw_dict:
            config.data = DataConfig(**raw_dict["data"])
        if "model" in raw_dict:
            config.model = ModelConfig(**raw_dict["model"])
        if "quantization" in raw_dict:
            config.quantization = QuantizationConfig(**raw_dict["quantization"])
        if "lora" in raw_dict:
            config.lora = LoRAConfig(**raw_dict["lora"])
        if "training" in raw_dict:
            config.training = TrainingConfig(**raw_dict["training"])
        if "evaluation" in raw_dict:
            eval_dict = raw_dict["evaluation"].copy()
            if "benchmark_thresholds" in eval_dict:
                eval_dict["benchmark_thresholds"] = BenchmarkThresholds(
                    **eval_dict["benchmark_thresholds"]
                )
            config.evaluation = EvaluationConfig(**eval_dict)
        if "serving" in raw_dict:
            config.serving = ServingConfig(**raw_dict["serving"])
        if "dpo" in raw_dict:
            config.dpo = DPOConfig(**raw_dict["dpo"])

        return config

    def to_yaml(self, yaml_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(yaml_path)), exist_ok=True)
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(asdict(self), f, default_flow_style=False, sort_keys=False)
