"""Запуск эксперимента классификации новостей с Qwen3 в FP16."""

from experiment import run_experiment_cli


def main() -> None:
    run_experiment_cli("FP16")


if __name__ == "__main__":
    main()
