"""Запуск эксперимента классификации новостей с Qwen3 в NF4."""

from experiment import run_experiment_cli


def main() -> None:
    run_experiment_cli("NF4")


if __name__ == "__main__":
    main()
    