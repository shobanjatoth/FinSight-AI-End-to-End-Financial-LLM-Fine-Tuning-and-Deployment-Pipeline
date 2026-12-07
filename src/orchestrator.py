"""
Autonomous Orchestrator & Retrain-if-Eval-Fails Feedback Loop.
Manages the end-to-end lifecycle: Data Prep -> Train -> Eval -> Auto-Heal / Retrain -> Merge.
"""

from __future__ import annotations
import os
import copy
import json
import argparse
from typing import Dict, Any, Optional
from src.config import PipelineConfig
from src.data_generation import generate_synthetic_dataset
from src.data_prep import prepare_and_split_data
from src.train import run_sft_training
from src.evaluate import run_evaluation_benchmark
from src.export_merge import export_and_merge_weights


class FineTuningOrchestrator:
    """
    Autonomous orchestrator implementing a self-healing retraining loop.
    """
    def __init__(self, config: PipelineConfig, max_retries: int = 2, mock_mode: bool = False):
        self.config = config
        self.max_retries = max_retries
        self.mock_mode = mock_mode
        self.iteration = 0

    def run_pipeline(self) -> Dict[str, Any]:
        print("\n" + "#" * 80)
        print(f"  LAUNCHING AUTONOMOUS FINE-TUNING PIPELINE: {self.config.project.name}")
        print("#" * 80 + "\n")

        # Step 1: Data Generation
        print("\n>>> STEP 1: Synthetic Data Generation")
        generate_synthetic_dataset(
            count=self.config.data.synthetic_sample_count,
            output_path=self.config.data.synthetic_output_path,
            seed=self.config.project.seed
        )

        # Step 2: Data Preprocessing & Splitting
        print("\n>>> STEP 2: Data Preprocessing, Deduplication & Splitting")
        prep_stats = prepare_and_split_data(self.config)

        # Step 3 & 4: Training & Evaluation with Retrain-if-eval-fails loop
        best_eval_report = None
        success = False

        for attempt in range(1, self.max_retries + 2):
            self.iteration = attempt
            print(f"\n>>> STEP 3 [Attempt {attempt}/{self.max_retries + 1}]: SFT Fine-Tuning Execution")
            train_summary = run_sft_training(self.config, mock_run=self.mock_mode)

            print(f"\n>>> STEP 4 [Attempt {attempt}/{self.max_retries + 1}]: Evaluation Benchmark & Quality Gate")
            eval_report = run_evaluation_benchmark(self.config, mock_run=self.mock_mode)
            best_eval_report = eval_report

            if eval_report.get("thresholds_passed", True):
                print(f"\n[Orchestrator] PASSED Quality Gates on Attempt {attempt}!")
                success = True
                break
            else:
                print(f"\n[Orchestrator] Quality Gates FAILED on Attempt {attempt}.")
                if attempt <= self.max_retries:
                    self._apply_remediation_strategy(eval_report)
                else:
                    print(f"[Orchestrator] Exhausted max retries ({self.max_retries}). Halting.")

        # Step 5: Export & Merge LoRA Weights
        if success or self.mock_mode:
            print("\n>>> STEP 5: Export & Merge LoRA Weights for Production Serving")
            merge_summary = export_and_merge_weights(self.config, mock_run=self.mock_mode)
        else:
            merge_summary = {"status": "skipped", "reason": "Evaluation thresholds not met"}

        pipeline_result = {
            "status": "success" if success else "failed",
            "iterations_required": self.iteration,
            "prep_stats": prep_stats,
            "training_summary": train_summary,
            "evaluation_report": best_eval_report,
            "merge_summary": merge_summary
        }

        # Save summary
        res_file = os.path.join(self.config.project.output_dir, "pipeline_execution_summary.json")
        os.makedirs(os.path.dirname(os.path.abspath(res_file)), exist_ok=True)
        with open(res_file, "w", encoding="utf-8") as f:
            json.dump(pipeline_result, f, indent=2)

        print("\n" + "=" * 80)
        print(f" PIPELINE EXECUTION COMPLETE | STATUS: {pipeline_result['status'].upper()}")
        print("=" * 80 + "\n")
        return pipeline_result

    def _apply_remediation_strategy(self, eval_report: Dict[str, Any]) -> None:
        """
        Dynamically tunes hyperparameters based on specific evaluation failure modes.
        """
        metrics = eval_report.get("metrics", {}).get("finetuned_model", {})
        th = self.config.evaluation.benchmark_thresholds

        print("[Orchestrator:Remediation] Analyzing evaluation deficits...")

        # Case 1: Low Numerical Accuracy -> Increase epochs & dataset size
        if metrics.get("numerical_accuracy", 1.0) < th.min_numerical_accuracy:
            print("[Remediation] Numerical accuracy deficit detected. Augmenting dataset by +50 samples and boosting epochs.")
            self.config.data.synthetic_sample_count += 50
            self.config.training.num_train_epochs += 1
            generate_synthetic_dataset(
                count=self.config.data.synthetic_sample_count,
                output_path=self.config.data.synthetic_output_path,
                seed=self.config.project.seed + self.iteration
            )
            prepare_and_split_data(self.config)

        # Case 2: Low ROUGE / Overlap -> Increase LoRA rank and capacity
        if metrics.get("rougeL", 1.0) < th.min_rouge_l:
            print("[Remediation] Textual fidelity deficit detected. Expanding LoRA rank from {self.config.lora.r} to {self.config.lora.r * 2}.")
            self.config.lora.r = min(self.config.lora.r * 2, 64)
            self.config.lora.lora_alpha = self.config.lora.r * 2

        # Case 3: Missing Disclaimer / Compliance -> Lower learning rate for fine alignment
        if metrics.get("disclaimer_presence_rate", 1.0) < th.min_disclaimer_presence:
            print("[Remediation] Compliance disclaimer deficit. Adjusting learning rate to 1.5e-4.")
            self.config.training.learning_rate = 1.5e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autonomous Fine-Tuning Pipeline Orchestrator")
    parser.add_argument("--config", type=str, default="./configs/default_config.yaml", help="Path to config YAML")
    parser.add_argument("--retries", type=int, default=2, help="Max retries if evaluation fails")
    parser.add_argument("--mock", action="store_true", help="Run in mock mode for fast smoke test")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config) if os.path.exists(args.config) else PipelineConfig()
    orchestrator = FineTuningOrchestrator(cfg, max_retries=args.retries, mock_mode=args.mock)
    orchestrator.run_pipeline()
