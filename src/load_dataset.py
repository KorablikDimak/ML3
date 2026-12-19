"""Загрузка датасета русских новостей с Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
DATASET_DIR = DATA_DIR / "rus_news_classifier"
DATASET_ID = "data-silence/rus_news_classifier"


def load_dataset(force: bool = False) -> None:
    """Загружает датасет и сохраняет его в data/rus_news_classifier."""
    try:
        from datasets import load_dataset as load_huggingface_dataset
    except ImportError as exc:
        raise SystemExit("Установите библиотеку datasets: pip install datasets") from exc

    if DATASET_DIR.exists() and not force:
        print(f"Датасет уже существует: {DATASET_DIR}. Для повторной загрузки используйте --force.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_huggingface_dataset(DATASET_ID)

    with tempfile.TemporaryDirectory(prefix=".rus_news_classifier_", dir=DATA_DIR) as temp_dir:
        staged_dataset = Path(temp_dir) / "dataset"
        dataset.save_to_disk(str(staged_dataset))

        backup = Path(temp_dir) / "previous_dataset"
        if DATASET_DIR.exists():
            DATASET_DIR.replace(backup)
        try:
            staged_dataset.replace(DATASET_DIR)
        except Exception:
            if backup.exists():
                backup.replace(DATASET_DIR)
            raise

    print(f"Датасет сохранён в {DATASET_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="перезагрузить датасет, заменив существующий каталог",
    )
    args = parser.parse_args()
    load_dataset(force=args.force)


if __name__ == "__main__":
    main()
