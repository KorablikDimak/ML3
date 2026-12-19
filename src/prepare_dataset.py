"""Сохраняет случайные тексты датасета в папки по классам."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
import json
from pathlib import Path
import random
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
DATASET_DIR = DATA_DIR / "rus_news_classifier"
METADATA_PATH = DATA_DIR / "metadata.json"
OUTPUT_DIR = DATA_DIR / "texts"
SAMPLES_PER_CLASS = 100


def select_samples(
        dataset: Any,
        metadata: Mapping[str, Any],
        samples_per_class: int = SAMPLES_PER_CLASS,
        seed: int | None = None,
) -> dict[str, list[str]]:
    """Выбирает случайные тексты по меткам классов из метаданных."""
    class_distribution = metadata.get("class_distribution")
    if not isinstance(class_distribution, Mapping) or not class_distribution:
        raise ValueError("В метаданных отсутствует распределение классов")

    class_id_to_name = {}
    class_names = {}
    for metadata_name, class_info in class_distribution.items():
        class_name = class_info.get("class_name", metadata_name)
        class_id = class_info.get("class_id")
        if not isinstance(class_name, str) or not class_name:
            raise ValueError(f"Некорректное имя класса: {class_name!r}")
        if class_id in class_id_to_name:
            raise ValueError(f"Повторяющийся class_id: {class_id}")
        class_id_to_name[class_id] = class_name
        class_names[class_name] = class_name

    candidates: dict[str, list[tuple[Any, int]]] = defaultdict(list)
    splits = dataset.items() if isinstance(dataset, Mapping) else (("dataset", dataset),)
    for _, split in splits:
        labels = split["labels"]
        for index, label in enumerate(labels):
            if isinstance(label, bool):
                raise ValueError("Булево значение не может быть меткой класса")
            if label in class_id_to_name:
                class_name = class_id_to_name[label]
            elif isinstance(label, str) and label in class_names:
                class_name = label
            else:
                raise ValueError(f"Метка класса {label!r} отсутствует в метаданных")
            candidates[class_name].append((split, index))

    generator = random.Random(seed)
    samples = {}
    for class_name in class_names:
        class_candidates = candidates[class_name]
        selected = generator.sample(class_candidates, min(samples_per_class, len(class_candidates)))
        texts = []
        for split, index in selected:
            text = split[index]["news"]
            if not isinstance(text, str):
                raise ValueError(f"Текст для класса {class_name!r} должен быть строкой")
            texts.append(text)
        samples[class_name] = texts

    return samples


def write_samples(samples: Mapping[str, list[str]], output_dir: Path = OUTPUT_DIR) -> None:
    """Сохраняет тексты отдельными файлами, удаляя старые файлы скрипта."""
    for class_name, texts in samples.items():
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for old_file in class_dir.glob("sample_*.txt"):
            old_file.unlink()
        for index, text in enumerate(texts):
            file_path = class_dir / f"sample_{index:04d}.txt"
            file_path.write_text(text, encoding="utf-8")


def prepare_dataset(seed: int | None = None) -> None:
    """Загружает не более 1000 случайных текстов каждого класса и сохраняет их."""
    try:
        from datasets import load_from_disk
    except ImportError as exc:
        raise SystemExit("Установите библиотеку datasets: pip install datasets") from exc

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Датасет не найден в {DATASET_DIR}. Сначала запустите src/load_dataset.py"
        )
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Метаданные не найдены: {METADATA_PATH}")

    with METADATA_PATH.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    dataset = load_from_disk(str(DATASET_DIR))
    samples = select_samples(dataset, metadata, seed=seed)
    write_samples(samples)

    for class_name, texts in samples.items():
        print(f"{class_name}: сохранено текстов — {len(texts)}")
    print(f"Тексты сохранены в {OUTPUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="фиксированное зерно для воспроизводимой выборки")
    args = parser.parse_args()
    prepare_dataset(seed=args.seed)


if __name__ == "__main__":
    main()
