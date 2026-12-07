"""Unit tests for pipeline configuration."""
import os
import tempfile
import unittest
from src.config import PipelineConfig, ProjectConfig, LoRAConfig


class TestConfig(unittest.TestCase):
    def test_default_config_initialization(self):
        cfg = PipelineConfig()
        self.assertEqual(cfg.project.name, "finqa-forge")
        self.assertEqual(cfg.lora.r, 16)
        self.assertEqual(cfg.training.learning_rate, 2.0e-4)
        self.assertTrue(cfg.training.bf16)
        self.assertIn("q_proj", cfg.lora.target_modules)

    def test_config_yaml_roundtrip(self):
        cfg = PipelineConfig()
        cfg.project.experiment_name = "test-exp-01"
        cfg.lora.r = 32

        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            cfg.to_yaml(tmp_path)
            loaded = PipelineConfig.from_yaml(tmp_path)
            self.assertEqual(loaded.project.experiment_name, "test-exp-01")
            self.assertEqual(loaded.lora.r, 32)
            self.assertTrue(loaded.training.bf16)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()
