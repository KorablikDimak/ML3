"""Построение матриц ошибок для результатов экспериментов классификации."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
except ImportError as error:
    raise SystemExit(
        "Для построения матриц ошибок установите matplotlib: python -m pip install matplotlib"
    ) from error

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
INVALID_PREDICTION_LABEL = "не распознано"
SKIPPED_CONTEXT_LABEL = "пропущено"


def load_predictions(predictions_path: Path) -> list[tuple[str, str]]:
    """Загружает фактические и предсказанные классы из JSONL-файла."""
    predictions = []
    with predictions_path.open(encoding="utf-8") as predictions_file:
        for line_number, line in enumerate(predictions_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Некорректный JSON в строке {line_number}: {predictions_path}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Ожидался JSON-объект в строке {line_number}: {predictions_path}")

            actual_label = record.get("true_label")
            if not isinstance(actual_label, str) or not actual_label:
                raise ValueError(f"В строке {line_number} отсутствует корректный true_label: {predictions_path}")

            predicted_label = record.get("predicted_label")
            if not isinstance(predicted_label, str) or not predicted_label:
                predicted_label = (
                    SKIPPED_CONTEXT_LABEL
                    if record.get("status") == "skipped_context"
                    else INVALID_PREDICTION_LABEL
                )
            predictions.append((actual_label, predicted_label))

    if not predictions:
        raise ValueError(f"В файле нет предсказаний: {predictions_path}")
    return predictions


def build_confusion_matrix(
        predictions: list[tuple[str, str]],
) -> tuple[list[str], list[str], list[list[float]]]:
    """Строит матрицу в процентах, нормированную по каждому фактическому классу."""
    actual_labels = sorted({actual for actual, _ in predictions})
    predicted_labels = sorted({predicted for _, predicted in predictions} | set(actual_labels))
    actual_indices = {label: index for index, label in enumerate(actual_labels)}
    predicted_indices = {label: index for index, label in enumerate(predicted_labels)}
    counts = [[0 for _ in actual_labels] for _ in predicted_labels]

    for actual, predicted in predictions:
        counts[predicted_indices[predicted]][actual_indices[actual]] += 1

    actual_totals = [sum(counts[row][column] for row in range(len(predicted_labels)))
                     for column in range(len(actual_labels))]
    percentages = [
        [100 * count / actual_totals[column] for column, count in enumerate(row)]
        for row in counts
    ]
    return actual_labels, predicted_labels, percentages


def save_error_matrix(predictions_path: Path) -> Path:
    """Сохраняет матрицу ошибок рядом с файлом предсказаний."""
    predictions = load_predictions(predictions_path)
    actual_labels, predicted_labels, percentages = build_confusion_matrix(predictions)
    experiment_name = predictions_path.parent.parent.name
    quantization = predictions_path.parent.name

    figure, axis = plt.subplots(
        figsize=(max(10, len(actual_labels) * 0.85), max(7, len(predicted_labels) * 0.65))
    )
    color_map = LinearSegmentedColormap.from_list("red_to_green", ["#d73027", "#1a9850"])
    image = axis.imshow(percentages, cmap=color_map, vmin=0, vmax=100, aspect="auto")
    axis.set_xticks(range(len(actual_labels)), labels=actual_labels, rotation=45, ha="right")
    axis.set_yticks(range(len(predicted_labels)), labels=predicted_labels)
    axis.set_xlabel("Фактический класс")
    axis.set_ylabel("Предсказанный класс")
    axis.set_title(f"Матрица ошибок: {experiment_name} ({quantization.upper()})")
    axis.set_xticks([index - 0.5 for index in range(len(actual_labels) + 1)], minor=True)
    axis.set_yticks([index - 0.5 for index in range(len(predicted_labels) + 1)], minor=True)
    axis.grid(which="minor", color="white", linestyle="-", linewidth=1)
    axis.tick_params(which="minor", bottom=False, left=False)

    for row_index, row in enumerate(percentages):
        for column_index, percentage in enumerate(row):
            axis.text(
                column_index,
                row_index,
                f"{percentage:.1f}%",
                ha="center",
                va="center",
                color="white" if percentage >= 55 else "black",
                fontsize=8,
            )

    color_bar = figure.colorbar(image, ax=axis, ticks=[0, 20, 40, 60, 80, 100])
    color_bar.set_label("Доля примеров фактического класса, %")
    figure.tight_layout()

    output_path = predictions_path.parent / "error_matrix.png"
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-name",
        help="обработать только указанный каталог эксперимента (по умолчанию — все эксперименты)",
    )
    parser.add_argument(
        "--quantization",
        type=str.lower,
        choices=("fp16", "int8", "nf4"),
        help="обработать только указанное квантование (по умолчанию — все квантования)",
    )
    args = parser.parse_args()

    if args.experiment_name:
        if Path(args.experiment_name).name != args.experiment_name or args.experiment_name in {".", ".."}:
            parser.error("имя эксперимента должно быть одним именем каталога")
        experiment_dir = RESULTS_DIR / args.experiment_name
        if args.quantization:
            prediction_files = [experiment_dir / args.quantization / "predictions.jsonl"]
        else:
            prediction_files = sorted(experiment_dir.glob("*/predictions.jsonl"))
    else:
        quantization_pattern = args.quantization or "*"
        prediction_files = sorted(RESULTS_DIR.glob(f"*/{quantization_pattern}/predictions.jsonl"))

    if not prediction_files or any(not path.is_file() for path in prediction_files):
        if args.experiment_name and args.quantization:
            missing_path = RESULTS_DIR / args.experiment_name / args.quantization / "predictions.jsonl"
            raise FileNotFoundError(f"Файл предсказаний не найден: {missing_path}")
        raise FileNotFoundError(f"В каталоге {RESULTS_DIR} не найдено predictions.jsonl")

    for predictions_path in prediction_files:
        output_path = save_error_matrix(predictions_path)
        print(f"Матрица ошибок сохранена: {output_path}")


if __name__ == "__main__":
    main()
