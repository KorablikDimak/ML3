"""Общий запуск экспериментов классификации новостей с Qwen3."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from qwen3_model import Qwen3Model

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_DIR / "prompts"
TEXTS_DIR = PROJECT_DIR / "data" / "texts"
RESULTS_DIR = PROJECT_DIR / "results"
MAX_NEW_TOKENS = 16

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
CLASS_ALIASES = {
    alias.lower(): class_name
    for class_name, russian_name in CLASS_NAMES_RU.items()
    for alias in (class_name, russian_name)
}
_RESPONSE_PUNCTUATION = re.compile(r"^[\s.,;:!?\"'`«»()\[\]{}]+|[\s.,;:!?\"'`«»()\[\]{}]+$")


def _resolve_prompt(prompt_name: str) -> Path:
    """Ищет промпт по имени файла в каталоге prompts."""
    if Path(prompt_name).name != prompt_name or prompt_name in {".", ".."}:
        raise ValueError("Укажите имя файла промпта без пути")
    filename = prompt_name if Path(prompt_name).suffix else f"{prompt_name}.txt"
    prompt_path = PROMPTS_DIR / filename
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Файл промпта не найден: {prompt_path}")
    return prompt_path


def _normalize_class(value: str) -> str | None:
    """Преобразует точное название класса на русском или английском в имя папки."""
    normalized = _RESPONSE_PUNCTUATION.sub("", value.strip().lower()).strip()
    return CLASS_ALIASES.get(normalized)


def _load_texts(texts_dir: Path) -> list[tuple[Path, str, str]]:
    """Возвращает тексты из подпапок и соответствующие им метки классов."""
    if not texts_dir.is_dir():
        raise FileNotFoundError(f"Каталог с текстами не найден: {texts_dir}")

    text_files = sorted(texts_dir.rglob("*.txt"))
    if not text_files:
        raise ValueError(f"В каталоге нет файлов .txt: {texts_dir}")

    texts = []
    for text_path in text_files:
        class_name = _normalize_class(text_path.parent.name)
        if class_name is None:
            raise ValueError(f"Неизвестный класс в пути к тексту: {text_path}")
        texts.append((text_path, class_name, text_path.read_text(encoding="utf-8")))
    return texts


def _calculate_metrics(
        y_true: list[str],
        y_pred: list[str],
        total_texts: int,
        skipped_context_texts: int,
        skipped_invalid_prediction_texts: int,
        prefill_times: list[float],
        decode_times: list[float],
        input_tokens: list[int],
        output_tokens: list[int],
        vram_usage_mb: float,
) -> dict[str, Any]:
    """Вычисляет accuracy, macro-метрики и агрегированные показатели инференса."""
    evaluated_texts = len(y_true)
    skipped_texts = skipped_context_texts + skipped_invalid_prediction_texts
    if evaluated_texts:
        accuracy = sum(actual == predicted for actual, predicted in zip(y_true, y_pred)) / evaluated_texts
        counts = Counter(zip(y_true, y_pred))
        class_precisions = []
        class_recalls = []
        class_f1s = []
        for class_name in CLASS_NAMES_RU:
            true_positive = counts[(class_name, class_name)]
            false_positive = sum(counts[(actual, class_name)] for actual in CLASS_NAMES_RU if actual != class_name)
            false_negative = sum(
                counts[(class_name, predicted)] for predicted in CLASS_NAMES_RU if predicted != class_name)
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
            recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            class_precisions.append(precision)
            class_recalls.append(recall)
            class_f1s.append(f1)
        precision = sum(class_precisions) / len(class_precisions)
        recall = sum(class_recalls) / len(class_recalls)
        f1 = sum(class_f1s) / len(class_f1s)
    else:
        accuracy = precision = recall = f1 = None

    prefill_time_total = sum(prefill_times)
    decode_time_total = sum(decode_times)
    return {
        "accuracy": accuracy,
        "vram_usage_mb": vram_usage_mb,
        "average_prefill_time": sum(prefill_times) / len(prefill_times) if prefill_times else None,
        "average_decode_time": sum(decode_times) / len(decode_times) if decode_times else None,
        "average_prefill_speed": sum(input_tokens) / prefill_time_total if prefill_time_total > 0 else None,
        "average_decode_speed": sum(output_tokens) / decode_time_total if decode_time_total > 0 else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "precision_recall_f1_average": "macro",
        "total_texts": total_texts,
        "evaluated_texts": evaluated_texts,
        "skipped_texts": skipped_texts,
        "skipped_context_texts": skipped_context_texts,
        "skipped_invalid_prediction_texts": skipped_invalid_prediction_texts,
    }


def run_experiment(
        model: Qwen3Model,
        prompt_template: str,
        experiment_name: str,
        texts_dir: Path = TEXTS_DIR,
        results_dir: Path = RESULTS_DIR,
        quantization: str = "FP16",
) -> dict[str, Any]:
    """Классифицирует все тексты и сохраняет предсказания и метрики эксперимента."""
    if Path(experiment_name).name != experiment_name or experiment_name in {".", ".."}:
        raise ValueError("Имя эксперимента должно быть одним именем каталога")
    quantization = quantization.upper()
    if quantization not in {"FP16", "INT8", "NF4"}:
        raise ValueError("quantization must be one of: 'FP16', 'INT8', 'NF4'")

    texts = _load_texts(texts_dir)
    experiment_dir = results_dir / experiment_name / quantization.lower()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = experiment_dir / "predictions.jsonl"

    y_true = []
    y_pred = []
    prefill_times = []
    decode_times = []
    input_tokens = []
    output_tokens = []
    skipped_context_texts = 0
    skipped_invalid_prediction_texts = 0
    vram_samples = [float(model.get_vram_usage().reserved_mb)]
    context_window = model.context_window

    with predictions_path.open("w", encoding="utf-8") as predictions_file:
        for index, (text_path, true_label, text) in enumerate(texts, start=1):
            prompt = prompt_template.replace("{text}", text)
            prompt_token_count = model.count_prompt_tokens(prompt)
            remaining_context = context_window - prompt_token_count
            record: dict[str, Any] = {
                "file": text_path.relative_to(texts_dir).as_posix(),
                "true_label": true_label,
                "predicted_label": None,
                "status": "evaluated",
                "raw_response": None,
                "input_tokens": prompt_token_count,
            }

            if remaining_context < 1:
                record["status"] = "skipped_context"
                record["reason"] = "prompt_exceeds_context_window"
                skipped_context_texts += 1
            else:
                max_new_tokens = min(MAX_NEW_TOKENS, remaining_context)
                response, debug_info = model.generate(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
                predicted_label = _normalize_class(response)
                record["raw_response"] = response
                record["output_tokens"] = debug_info.output_tokens
                record["prefill_time_seconds"] = debug_info.processing_time_seconds
                record["decode_time_seconds"] = debug_info.generation_time_seconds

                if predicted_label is None:
                    record["status"] = "skipped_invalid_prediction"
                    record["reason"] = "response_is_not_a_class_name"
                    skipped_invalid_prediction_texts += 1
                else:
                    record["predicted_label"] = predicted_label
                    y_true.append(true_label)
                    y_pred.append(predicted_label)
                    prefill_times.append(float(debug_info.processing_time_seconds))
                    decode_times.append(float(debug_info.generation_time_seconds))
                    input_tokens.append(int(debug_info.input_tokens))
                    output_tokens.append(int(debug_info.output_tokens))

                vram_samples.append(float(debug_info.vram_usage.reserved_mb))

            predictions_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            predictions_file.flush()
            if index % 100 == 0 or index == len(texts):
                print(f"Обработано {index}/{len(texts)} текстов")

    metrics = _calculate_metrics(
        y_true=y_true,
        y_pred=y_pred,
        total_texts=len(texts),
        skipped_context_texts=skipped_context_texts,
        skipped_invalid_prediction_texts=skipped_invalid_prediction_texts,
        prefill_times=prefill_times,
        decode_times=decode_times,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        vram_usage_mb=max(vram_samples),
    )
    metrics_path = experiment_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Метрики сохранены: {metrics_path}")
    return metrics


def run_experiment_cli(quantization: str) -> None:
    """Запускает эксперимент с заданным режимом квантования через CLI."""
    quantization = quantization.upper()
    if quantization not in {"FP16", "INT8", "NF4"}:
        raise ValueError("quantization must be one of: 'FP16', 'INT8', 'NF4'")

    parser = argparse.ArgumentParser(description=f"Эксперимент классификации Qwen3 ({quantization})")
    parser.add_argument("prompt_name", help="имя файла промпта из prompts/ (расширение .txt необязательно)")
    parser.add_argument(
        "--experiment-name",
        help="имя каталога результатов (по умолчанию — имя промпта)",
    )
    args = parser.parse_args()

    prompt_path = _resolve_prompt(args.prompt_name)
    prompt_template = prompt_path.read_text(encoding="utf-8")
    experiment_name = args.experiment_name or prompt_path.stem
    model = Qwen3Model(quantization)
    run_experiment(model, prompt_template, experiment_name, quantization=quantization)
