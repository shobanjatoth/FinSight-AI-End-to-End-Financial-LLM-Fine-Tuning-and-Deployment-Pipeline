"""Smoke tests for the end-to-end pipeline lifecycle."""
import os
import shutil
import tempfile
import unittest
from src.config import PipelineConfig
from src.data_generation import generate_synthetic_dataset
from src.data_prep import prepare_and_split_data
from src.train import run_sft_training
from src.evaluate import run_evaluation_benchmark
from src.export_merge import export_and_merge_weights
from src.orchestrator import FineTuningOrchestrator


class TestPipelineSmoke(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_full_pipeline_smoke(self):
        cfg = PipelineConfig()
        cfg.data.synthetic_sample_count = 20
        cfg.data.synthetic_output_path = os.path.join(self.temp_dir, "synthetic.jsonl")
        cfg.data.processed_dir = os.path.join(self.temp_dir, "processed")
        cfg.data.train_path = os.path.join(self.temp_dir, "processed", "train.jsonl")
        cfg.data.val_path = os.path.join(self.temp_dir, "processed", "val.jsonl")
        cfg.data.test_path = os.path.join(self.temp_dir, "processed", "test.jsonl")
        cfg.project.output_dir = os.path.join(self.temp_dir, "outputs", "adapter")
        cfg.serving.model_dir = os.path.join(self.temp_dir, "outputs", "merged")

        # 1. Synthetic generation
        samples = generate_synthetic_dataset(
            count=cfg.data.synthetic_sample_count,
            output_path=cfg.data.synthetic_output_path
        )
        self.assertEqual(len(samples), 20)
        self.assertTrue(os.path.exists(cfg.data.synthetic_output_path))

        # 2. Preprocessing & Splitting
        stats = prepare_and_split_data(cfg)
        self.assertGreater(stats["train_count"], 0)
        self.assertTrue(os.path.exists(cfg.data.train_path))
        self.assertTrue(os.path.exists(cfg.data.val_path))
        self.assertTrue(os.path.exists(cfg.data.test_path))

        # 3. Mock SFT Training
        train_summary = run_sft_training(cfg, mock_run=True)
        self.assertEqual(train_summary["status"], "success")
        self.assertTrue(os.path.exists(os.path.join(cfg.project.output_dir, "adapter_config.json")))

        # 4. Evaluation Benchmark
        eval_report = run_evaluation_benchmark(cfg, mock_run=True)
        self.assertTrue(eval_report["thresholds_passed"])
        self.assertIn("rougeL", eval_report["metrics"]["finetuned_model"])
        self.assertGreater(eval_report["metrics"]["finetuned_model"]["numerical_accuracy"], 0.80)

        # 5. LoRA Merge
        merge_summary = export_and_merge_weights(cfg, mock_run=True)
        self.assertEqual(merge_summary["status"], "success")
        self.assertTrue(os.path.exists(os.path.join(cfg.serving.model_dir, "config.json")))


if __name__ == "__main__":
    unittest.main()
