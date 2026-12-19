"""Запуск эксперимента классификации новостей с Qwen3 в INT8."""

from experiment import run_experiment_cli


def main() -> None:
    run_experiment_cli("INT8")


if __name__ == "__main__":
    main()
