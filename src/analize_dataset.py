"""Удаление повторов и подготовка метаданных датасета русских новостей."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import statistics
import tempfile
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
DATASET_DIR = DATA_DIR / "rus_news_classifier"
METADATA_PATH = DATA_DIR / "metadata.json"

CLASS_NAMES = (
    "climate",
    "conflicts",
    "culture",
    "economy",
    "gloss",
    "health",
    "politics",
    "science",
    "society",
    "sports",
    "travel",
)
CLASS_NAMES_RU = {
    "climate": "климат",
    "conflicts": "конфликты",
    "culture": "культура",
    "economy": "экономика",
    "gloss": "глянец",
    "health": "здоровье",
    "politics": "политика",
    "science": "наука",
    "society": "общество",
    "sports": "спорт",
    "travel": "путешествия",
}


def find_unique_indices(
        records: Iterable[Mapping[str, Any]],
        seen_texts: set[str] | None = None,
) -> tuple[list[int], int]:
    """Возвращает индексы первых записей с уникальным текстом и число повторов."""
    seen = seen_texts if seen_texts is not None else set()
    unique_indices = []
    duplicates = 0

    for index, record in enumerate(records):
        text = record.get("news")
        if not isinstance(text, str):
            raise ValueError(f"В записи {index} поле 'news' должно быть строкой")
        if text in seen:
            duplicates += 1
            continue
        seen.add(text)
        unique_indices.append(index)

    return unique_indices, duplicates


def _iter_records(dataset: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(dataset, Mapping):
        for split in dataset.values():
            yield from split
    else:
        yield from dataset


def _class_info(label: Any, feature_names: list[str] | None) -> tuple[int | str, str, str]:
    if isinstance(label, bool):
        raise ValueError("Булево значение не может быть меткой класса")

    if isinstance(label, int):
        if feature_names is not None and 0 <= label < len(feature_names):
            class_name = feature_names[label]
        elif 0 <= label < len(CLASS_NAMES):
            class_name = CLASS_NAMES[label]
        else:
            class_name = str(label)
        class_id = label
    elif isinstance(label, str):
        class_name = label
        class_id = CLASS_NAMES.index(label) if label in CLASS_NAMES else label
    else:
        raise ValueError(f"Неподдерживаемый тип метки класса: {type(label).__name__}")

    return class_id, class_name, CLASS_NAMES_RU.get(class_name, class_name)


def build_metadata(
        dataset: Any,
        total_before_deduplication: int,
        duplicates_removed: int,
        feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Собирает общую статистику, распределение классов и длины текстов."""
    class_counts: Counter[tuple[int | str, str, str]] = Counter()
    class_lengths: dict[tuple[int | str, str, str], list[int]] = defaultdict(list)
    all_lengths = []

    for index, record in enumerate(_iter_records(dataset)):
        text = record.get("news")
        if not isinstance(text, str):
            raise ValueError(f"В записи {index} поле 'news' должно быть строкой")
        if "labels" not in record:
            raise ValueError("В датасете отсутствует поле 'labels'")

        class_info = _class_info(record["labels"], feature_names)
        text_length = len(text)
        class_counts[class_info] += 1
        class_lengths[class_info].append(text_length)
        all_lengths.append(text_length)

    total_after_deduplication = sum(class_counts.values())
    metadata: dict[str, Any] = {
        "dataset_size_before_deduplication": total_before_deduplication,
        "duplicate_news_removed": duplicates_removed,
        "dataset_size_after_deduplication": total_after_deduplication,
        "class_distribution": {},
    }

    all_classes = [
        (class_id, class_name, CLASS_NAMES_RU[class_name])
        for class_id, class_name in enumerate(CLASS_NAMES)
    ]
    for class_info in all_classes:
        class_id, class_name, class_name_ru = class_info
        lengths = class_lengths[class_info]
        count = class_counts[class_info]
        metadata["class_distribution"][class_name] = {
            "class_id": class_id,
            "class_name": class_name,
            "class_name_ru": class_name_ru,
            "count": count,
            "percentage": (
                100 * count / total_after_deduplication if total_after_deduplication else 0
            ),
            "min_length_chars": min(lengths) if lengths else None,
            "mean_length_chars": statistics.mean(lengths) if lengths else None,
            "median_length_chars": statistics.median(lengths) if lengths else None,
            "max_length_chars": max(lengths) if lengths else None,
        }

    metadata["text_length_all"] = {
        "count": len(all_lengths),
        "min_length_chars": min(all_lengths) if all_lengths else None,
        "mean_length_chars": statistics.mean(all_lengths) if all_lengths else None,
        "median_length_chars": statistics.median(all_lengths) if all_lengths else None,
        "max_length_chars": max(all_lengths) if all_lengths else None,
    }
    return metadata


def _save_cleaned_dataset(dataset: Any) -> None:
    """Заменяет сохранённый датасет очищенной версией с возможностью отката."""
    with tempfile.TemporaryDirectory(prefix=".rus_news_classifier_", dir=DATA_DIR) as temp_dir:
        staging_dir = Path(temp_dir) / "cleaned_dataset"
        dataset.save_to_disk(str(staging_dir))

        backup_dir = Path(temp_dir) / "original_dataset"
        DATASET_DIR.replace(backup_dir)
        try:
            staging_dir.replace(DATASET_DIR)
        except Exception:
            backup_dir.replace(DATASET_DIR)
            raise


def _write_metadata(metadata: dict[str, Any]) -> None:
    with METADATA_PATH.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
        metadata_file.write("\n")


def prepare_dataset() -> None:
    try:
        from datasets import DatasetDict, load_from_disk
    except ImportError as exc:
        raise SystemExit("Установите библиотеку datasets: pip install datasets") from exc

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Датасет не найден в {DATASET_DIR}. Сначала запустите src/load_dataset.py"
        )

    dataset = load_from_disk(str(DATASET_DIR))
    if isinstance(dataset, Mapping):
        total_before = sum(len(split) for split in dataset.values())
        feature_dataset = next(iter(dataset.values()), None)
    else:
        total_before = len(dataset)
        feature_dataset = dataset
    seen_texts: set[str] = set()
    duplicates_removed = 0

    if isinstance(dataset, Mapping):
        unique_indices = {}
        for split_name, split in dataset.items():
            indices, duplicate_count = find_unique_indices(split, seen_texts)
            unique_indices[split_name] = indices
            duplicates_removed += duplicate_count
        cleaned_dataset = DatasetDict(
            {split_name: split.select(unique_indices[split_name]) for split_name, split in dataset.items()}
        )
    else:
        unique_indices, duplicates_removed = find_unique_indices(dataset, seen_texts)
        cleaned_dataset = dataset.select(unique_indices)

    label_feature = feature_dataset.features.get("labels") if feature_dataset is not None else None
    feature_names = getattr(label_feature, "names", None)
    metadata = build_metadata(
        cleaned_dataset,
        total_before_deduplication=total_before,
        duplicates_removed=duplicates_removed,
        feature_names=feature_names,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if duplicates_removed:
        _save_cleaned_dataset(cleaned_dataset)
    _write_metadata(metadata)

    print(
        f"Подготовка завершена: удалено повторов — {duplicates_removed}; "
        f"метаданные сохранены в {METADATA_PATH}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare_dataset()


if __name__ == "__main__":
    main()
