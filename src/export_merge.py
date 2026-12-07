"""
LoRA Weight Merging & Export Module.
Merges low-rank adapter weights directly into base model checkpoint,
producing a standalone model ready for zero-overhead inference serving.
"""

from __future__ import annotations
import os
import json
import argparse
from typing import Dict, Any
from src.config import PipelineConfig


def export_and_merge_weights(config: PipelineConfig, mock_run: bool = False) -> Dict[str, Any]:
    """
    Merges LoRA adapter into base model weights and exports standalone directory.
    """
    output_merged_dir = config.serving.model_dir
    os.makedirs(output_merged_dir, exist_ok=True)

    print("=" * 70)
    print(f"Merging LoRA Weights -> {output_merged_dir}")
    print("=" * 70)

    if mock_run:
        print("[Merge:Mock] Writing mock merged model artifacts...")
        meta = {
            "status": "success",
            "mock": True,
            "base_model": config.model.base_model_name_or_path,
            "adapter_path": config.project.output_dir,
            "merged_output_dir": output_merged_dir,
            "architecture": "CausalLMMerged"
        }
        with open(os.path.join(output_merged_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"model_type": "qwen2", "vocab_size": 151936, "merged_finqa": True}, f, indent=2)
        with open(os.path.join(output_merged_dir, "merge_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[Merge:Mock] Export completed successfully to {output_merged_dir}")
        return meta

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    adapter_path = config.project.output_dir
    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"Adapter directory not found at {adapter_path}")

    print(f"[Merge] Loading base model: {config.model.base_model_name_or_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.base_model_name_or_path,
        trust_remote_code=config.model.trust_remote_code
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        config.model.base_model_name_or_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="cpu", # Merge in CPU memory for precision and VRAM independence
        trust_remote_code=config.model.trust_remote_code
    )

    print(f"[Merge] Loading LoRA adapter from {adapter_path}...")
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)

    print("[Merge] Merging adapter layers into base model parameters...")
    merged_model = peft_model.merge_and_unload()

    print(f"[Merge] Saving merged model and tokenizer to {output_merged_dir}...")
    merged_model.save_pretrained(output_merged_dir, max_shard_size="2GB")
    tokenizer.save_pretrained(output_merged_dir)

    summary = {
        "status": "success",
        "mock": False,
        "base_model": config.model.base_model_name_or_path,
        "adapter_path": adapter_path,
        "merged_output_dir": output_merged_dir
    }
    with open(os.path.join(output_merged_dir, "merge_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Merge] Successfully exported standalone merged model to {output_merged_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA Export & Merge Module")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml", help="Config YAML")
    parser.add_argument("--mock", action="store_true", help="Run mock merge")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config) if os.path.exists(args.config) else PipelineConfig()
    export_and_merge_weights(cfg, mock_run=args.mock)
