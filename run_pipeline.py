"""
Unified CLI Entry Point for LLM Fine-Tuning Pipeline.
Usage:
    python run_pipeline.py --mode full --config ./configs/default_config.yaml
    python run_pipeline.py --mode prep
    python run_pipeline.py --mode train
    python run_pipeline.py --mode eval
    python run_pipeline.py --mode merge
    python run_pipeline.py --mode serve
"""

from __future__ import annotations
import os
import sys
import argparse
from src.config import PipelineConfig
from src.data_generation import generate_synthetic_dataset
from src.data_prep import prepare_and_split_data
from src.train import run_sft_training
from src.dpo_train import run_dpo_training
from src.evaluate import run_evaluation_benchmark
from src.export_merge import export_and_merge_weights
from src.orchestrator import FineTuningOrchestrator


def main():
    parser = argparse.ArgumentParser(description="FinQA LLM Fine-Tuning Pipeline CLI")
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "generate", "prep", "train", "dpo", "eval", "merge", "serve", "orchestrate"],
        help="Pipeline phase to execute"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/default_config.yaml",
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock/smoke mode for rapid verification without heavy GPU training"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for serving API"
    )

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("      FinQA-LoRA: End-to-End LLM Fine-Tuning Pipeline")
    print("=" * 80)
    print(f"Mode: {args.mode.upper()} | Config: {args.config} | Mock Mode: {args.mock}\n")

    cfg = PipelineConfig.from_yaml(args.config) if os.path.exists(args.config) else PipelineConfig()

    if args.mode == "generate":
        generate_synthetic_dataset(
            count=cfg.data.synthetic_sample_count,
            output_path=cfg.data.synthetic_output_path,
            seed=cfg.project.seed
        )

    elif args.mode == "prep":
        prepare_and_split_data(cfg)

    elif args.mode == "train":
        run_sft_training(cfg, mock_run=args.mock)

    elif args.mode == "dpo":
        run_dpo_training(cfg, mock_run=args.mock)

    elif args.mode == "eval":
        run_evaluation_benchmark(cfg, mock_run=args.mock)

    elif args.mode == "merge":
        export_and_merge_weights(cfg, mock_run=args.mock)

    elif args.mode == "serve":
        import uvicorn
        from src.serve import app
        print(f"[Serve] Starting API server on http://{cfg.serving.host}:{args.port}...")
        uvicorn.run(app, host=cfg.serving.host, port=args.port)

    elif args.mode in ("full", "orchestrate"):
        orchestrator = FineTuningOrchestrator(cfg, max_retries=2, mock_mode=args.mock)
        orchestrator.run_pipeline()


if __name__ == "__main__":
    main()
