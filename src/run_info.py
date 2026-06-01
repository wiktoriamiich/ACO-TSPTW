import json
from datetime import datetime
from pathlib import Path
from typing import Any


def ensure_parent_dir(path: str | Path) -> None:
    """
    Tworzy katalog nadrzędny dla pliku, jeżeli jeszcze nie istnieje.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def save_run_config(
    save_path: str | Path,
    data_source: str,
    penalty_lambda: float,
    n_nodes: int,
    n_customers: int,
    aco_params: dict[str, Any],
    aco_2opt_params: dict[str, Any],
    csv_10_filename: str,
    csv_20_filename: str,
    benchmark_filename: str,
) -> None:
    """
    Zapisuje konfigurację pojedynczego uruchomienia do pliku JSON.
    """

    save_path = Path(save_path)
    ensure_parent_dir(save_path)

    run_config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data": {
            "data_source": data_source,
            "csv_10_filename": csv_10_filename,
            "csv_20_filename": csv_20_filename,
            "benchmark_filename": benchmark_filename,
            "n_nodes": n_nodes,
            "n_customers": n_customers,
        },
        "objective_function": {
            "formula": "objective = distance + penalty_lambda * total_lateness",
            "penalty_lambda": penalty_lambda,
        },
        "aco_params": aco_params,
        "aco_2opt_params": aco_2opt_params,
    }

    with save_path.open("w", encoding="utf-8") as file:
        json.dump(
            run_config,
            file,
            indent=4,
            ensure_ascii=False,
        )