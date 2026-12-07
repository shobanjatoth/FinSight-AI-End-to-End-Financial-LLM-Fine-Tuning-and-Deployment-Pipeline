"""
Direct Preference Optimization (DPO) Module.
Extends SFT fine-tuning by aligning model outputs with preference pairs
(e.g., favoring compliance disclaimers & precision over hallucinated financial advice).
"""

from __future__ import annotations
import os
import json
import argparse
from typing import Dict, Any, Optional
from src.config import PipelineConfig


def run_dpo_training(config: PipelineConfig, mock_run: bool = False) -> Dict[str, Any]:
    """
    Runs DPO training on preference pairs: chosen vs rejected.
    """
    print("=" * 70)
    print(f"Starting Direct Preference Optimization (DPO)")
    print(f"Beta: {config.dpo.beta} | Loss: {config.dpo.loss_type}")
    print("=" * 70)

    if mock_run:
        print("[DPO:Mock] Executing mock DPO training run...")
        os.makedirs(os.path.dirname(os.path.abspath(config.dpo.dpo_dataset_path)), exist_ok=True)
        summary = {
            "status": "success",
            "mock": True,
            "dpo_loss": 0.182,
            "rewards_chosen": 0.42,
            "rewards_rejected": -0.58,
            "rewards_margins": 1.00,
            "output_dir": "./outputs/dpo_aligned"
        }
        with open("./outputs/dpo_aligned_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, LoraConfig, get_peft_model, TaskType
    from trl import DPOTrainer, DPOConfig

    if not os.path.exists(config.dpo.dpo_dataset_path):
        raise FileNotFoundError(f"DPO dataset not found at {config.dpo.dpo_dataset_path}. Run data_generation first.")

    dataset = load_dataset("json", data_files={"train": config.dpo.dpo_dataset_path})["train"]
    print(f"[DPO] Loaded {len(dataset)} preference pairs.")

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.base_model_name_or_path,
        trust_remote_code=config.model.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model_path = config.project.output_dir if os.path.exists(config.project.output_dir) else config.model.base_model_name_or_path
    print(f"[DPO] Loading reference/policy model from {base_model_path}...")

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=config.project.device_map if torch.cuda.is_available() else None,
        trust_remote_code=config.model.trust_remote_code
    )

    dpo_args = DPOConfig(
        output_dir="./outputs/dpo_aligned",
        beta=config.dpo.beta,
        loss_type=config.dpo.loss_type,
        learning_rate=config.dpo.learning_rate,
        num_train_epochs=config.dpo.num_train_epochs,
        per_device_train_batch_size=config.dpo.per_device_train_batch_size,
        gradient_accumulation_steps=config.dpo.gradient_accumulation_steps,
        warmup_ratio=config.dpo.warmup_ratio,
        max_length=config.dpo.max_length,
        max_prompt_length=config.dpo.max_prompt_length,
        max_target_length=config.dpo.max_target_length,
        logging_steps=5,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
        report_to=["tensorboard"]
    )

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj"]
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config
    )

    print("[DPO] Starting DPO alignment loop...")
    trainer.train()
    trainer.model.save_pretrained("./outputs/dpo_aligned")
    tokenizer.save_pretrained("./outputs/dpo_aligned")

    summary = {
        "status": "success",
        "mock": False,
        "output_dir": "./outputs/dpo_aligned",
        "samples_aligned": len(dataset)
    }
    with open("./outputs/dpo_aligned_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DPO Alignment Module")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml", help="Path to config")
    parser.add_argument("--mock", action="store_true", help="Run mock DPO")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config) if os.path.exists(args.config) else PipelineConfig()
    run_dpo_training(cfg, mock_run=args.mock)
