"""
Parameter-Efficient Fine-Tuning (LoRA / QLoRA) Module.
Uses Hugging Face Transformers, PEFT, TRL (SFTTrainer), and BitsAndBytes.
Supports single GPU, mixed precision (BF16/FP16), gradient accumulation,
early stopping, and TensorBoard logging.
"""

from __future__ import annotations
import os
import sys
import json
import argparse
from typing import Dict, Any, Optional
from src.config import PipelineConfig


def run_sft_training(config: PipelineConfig, mock_run: bool = False) -> Dict[str, Any]:
    """
    Executes the full SFT training pipeline with LoRA/QLoRA.
    """
    print("=" * 70)
    print(f"Starting Fine-Tuning: {config.project.experiment_name}")
    print(f"Base Model: {config.model.base_model_name_or_path}")
    print(f"LoRA Rank: {config.lora.r}, Alpha: {config.lora.lora_alpha}")
    print("=" * 70)

    if mock_run:
        print("[Train:Mock] Executing fast mock training run for pipeline verification...")
        os.makedirs(config.project.output_dir, exist_ok=True)
        summary = {
            "status": "success",
            "mock": True,
            "train_loss": 0.3421,
            "eval_loss": 0.4105,
            "epochs_completed": config.training.num_train_epochs,
            "output_dir": config.project.output_dir,
            "base_model": config.model.base_model_name_or_path
        }
        with open(os.path.join(config.project.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        # Create adapter config mock
        adapter_cfg = {
            "base_model_name_or_path": config.model.base_model_name_or_path,
            "r": config.lora.r,
            "lora_alpha": config.lora.lora_alpha,
            "target_modules": config.lora.target_modules
        }
        with open(os.path.join(config.project.output_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(adapter_cfg, f, indent=2)
        print(f"[Train:Mock] Saved mock checkpoint artifacts to {config.project.output_dir}")
        return summary

    import torch
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        TrainerCallback
    )
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        TaskType
    )
    from trl import SFTTrainer, SFTConfig

    class LossLoggingCallback(TrainerCallback):
        def __init__(self, log_file: str):
            self.log_file = log_file
            self.history = []

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                step = state.global_step
                self.history.append({"step": step, **logs})
                os.makedirs(os.path.dirname(os.path.abspath(self.log_file)), exist_ok=True)
                with open(self.log_file, "w", encoding="utf-8") as f:
                    json.dump(self.history, f, indent=2)

    def get_torch_dtype(dtype_str: str) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32
        }
        return mapping.get(dtype_str.lower(), torch.float32)

    def build_bnb_config() -> Optional[BitsAndBytesConfig]:
        if not torch.cuda.is_available():
            print("[Train] CUDA not available. Disabling BitsAndBytes quantization.")
            return None
        if config.quantization.load_in_4bit:
            compute_dtype = get_torch_dtype(config.quantization.bnb_4bit_compute_dtype)
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=config.quantization.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=config.quantization.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=compute_dtype
            )
        elif config.quantization.load_in_8bit:
            return BitsAndBytesConfig(load_in_8bit=True)
        return None

    def format_chatml_prompts(batch: Dict[str, Any], tokenizer: AutoTokenizer) -> Dict[str, Any]:
        formatted_texts = []
        for messages in batch["messages"]:
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            else:
                text = ""
                for m in messages:
                    text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            formatted_texts.append(text)
        return {"text": formatted_texts}

    data_files = {
        "train": config.data.train_path,
        "validation": config.data.val_path
    }
    raw_datasets = load_dataset("json", data_files=data_files)
    print(f"[Train] Loaded Train size: {len(raw_datasets['train'])}, Val size: {len(raw_datasets['validation'])}")

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.base_model_name_or_path,
        trust_remote_code=config.model.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = build_bnb_config()
    torch_dtype = get_torch_dtype(config.model.torch_dtype) if torch.cuda.is_available() else torch.float32

    model_kwargs = {
        "trust_remote_code": config.model.trust_remote_code,
        "torch_dtype": torch_dtype,
        "device_map": config.project.device_map if torch.cuda.is_available() else None,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config

    print(f"[Train] Loading base model from {config.model.base_model_name_or_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        config.model.base_model_name_or_path,
        **model_kwargs
    )

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.training.gradient_checkpointing
        )

    peft_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        bias=config.lora.bias,
        task_type=TaskType.CAUSAL_LM,
        target_modules=config.lora.target_modules
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_dataset = raw_datasets["train"].map(
        lambda b: format_chatml_prompts(b, tokenizer),
        batched=True
    )
    eval_dataset = raw_datasets["validation"].map(
        lambda b: format_chatml_prompts(b, tokenizer),
        batched=True
    )

    is_cuda = torch.cuda.is_available()
    sft_config = SFTConfig(
        output_dir=config.project.output_dir,
        num_train_epochs=config.training.num_train_epochs,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        lr_scheduler_type=config.training.lr_scheduler_type,
        warmup_ratio=config.training.warmup_ratio,
        weight_decay=config.training.weight_decay,
        max_grad_norm=config.training.max_grad_norm,
        fp16=config.training.fp16 if is_cuda else False,
        bf16=config.training.bf16 if (is_cuda and torch.cuda.is_bf16_supported()) else False,
        logging_steps=config.training.logging_steps,
        eval_strategy=config.training.eval_strategy,
        eval_steps=config.training.eval_steps,
        save_strategy=config.training.save_strategy,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        load_best_model_at_end=config.training.load_best_model_at_end,
        metric_for_best_model=config.training.metric_for_best_model,
        greater_is_better=config.training.greater_is_better,
        logging_dir=config.project.logging_dir,
        report_to=config.training.report_to,
        max_seq_length=config.data.max_seq_length,
        dataset_text_field="text",
        packing=False
    )

    loss_log_file = os.path.join(config.project.output_dir, "loss_history.json")
    callbacks = [
        LossLoggingCallback(loss_log_file),
        EarlyStoppingCallback(
            early_stopping_patience=config.training.early_stopping_patience,
            early_stopping_threshold=config.training.early_stopping_threshold
        )
    ]

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        callbacks=callbacks
    )

    print("[Train] Commencing training loop...")
    train_result = trainer.train()

    print(f"[Train] Saving fine-tuned adapter to {config.project.output_dir}...")
    trainer.model.save_pretrained(config.project.output_dir)
    tokenizer.save_pretrained(config.project.output_dir)

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    summary = {
        "status": "success",
        "mock": False,
        "train_loss": metrics.get("train_loss", 0.0),
        "total_flos": metrics.get("total_flos", 0.0),
        "train_runtime": metrics.get("train_runtime", 0.0),
        "train_samples_per_second": metrics.get("train_samples_per_second", 0.0),
        "output_dir": config.project.output_dir
    }
    with open(os.path.join(config.project.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA / QLoRA SFT Training Module")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml", help="Path to config YAML")
    parser.add_argument("--mock", action="store_true", help="Run mock training for quick pipeline verification")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config) if os.path.exists(args.config) else PipelineConfig()
    run_sft_training(cfg, mock_run=args.mock)
