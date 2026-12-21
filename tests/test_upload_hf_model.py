import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "src" / "model" / "upload_hf_model.py"
SPEC = importlib.util.spec_from_file_location("upload_hf_model", SCRIPT_PATH)
assert SPEC and SPEC.loader
upload_hf_model = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(upload_hf_model)


MODEL_CARD = """---
library_name: transformers
base_model: /mnt/checkpoints/local-base
tags:
- generated_from_trainer
---

# Test model
"""


class UploadHfModelTests(unittest.TestCase):
    def _create_model_dir(self, root: Path) -> Path:
        model_dir = root / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}\n", encoding="utf-8")
        (model_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
        (model_dir / "README.md").write_text(MODEL_CARD, encoding="utf-8")
        return model_dir

    def test_update_model_card_base_model_replaces_local_path(self):
        with TemporaryDirectory() as directory:
            model_dir = self._create_model_dir(Path(directory))

            previous = upload_hf_model.update_model_card_base_model(
                model_dir, "Qwen/Qwen3-8B-Base"
            )

            card = upload_hf_model.ModelCard.load(model_dir / "README.md")
            self.assertEqual(previous, "/mnt/checkpoints/local-base")
            self.assertEqual(card.data.base_model, "Qwen/Qwen3-8B-Base")

    def test_validate_base_model_id_rejects_local_path(self):
        with self.assertRaisesRegex(ValueError, "Hugging Face model ID"):
            upload_hf_model.validate_base_model_id("/mnt/checkpoints/base")

    def test_dry_run_does_not_modify_model_card(self):
        with TemporaryDirectory() as directory:
            model_dir = self._create_model_dir(Path(directory))
            readme_path = model_dir / "README.md"
            original_readme = readme_path.read_text(encoding="utf-8")
            argv = [
                str(SCRIPT_PATH),
                "--model_dir",
                str(model_dir),
                "--repo_name",
                "owner/model",
                "--base",
                "Qwen/Qwen3-8B-Base",
                "--dry_run",
            ]

            with patch.object(sys, "argv", argv):
                upload_hf_model.main()

            self.assertEqual(readme_path.read_text(encoding="utf-8"), original_readme)

    @patch.object(upload_hf_model, "HfApi")
    def test_upload_updates_model_card_before_hub_calls(self, mock_hf_api):
        with TemporaryDirectory() as directory:
            model_dir = self._create_model_dir(Path(directory))
            argv = [
                str(SCRIPT_PATH),
                "--model_dir",
                str(model_dir),
                "--repo_name",
                "owner/model",
                "--base",
                "Qwen/Qwen3-8B-Base",
            ]

            with patch.object(sys, "argv", argv):
                upload_hf_model.main()

            card = upload_hf_model.ModelCard.load(model_dir / "README.md")
            self.assertEqual(card.data.base_model, "Qwen/Qwen3-8B-Base")
            mock_hf_api.return_value.create_repo.assert_called_once()
            mock_hf_api.return_value.upload_folder.assert_called_once()


if __name__ == "__main__":
    unittest.main()
