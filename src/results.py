from pathlib import Path
from typing import Any

import pandas as pd


def ensure_parent_dir(path: str | Path) -> None:
    """
    Tworzy katalog nadrzędny dla pliku, jeżeli jeszcze nie istnieje.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def create_result_row(
    method_name: str,
    route: list[int],
    evaluation: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Tworzy pojedynczy wiersz podsumowania wyniku danej metody.

    Opcjonalnie można przekazać metadata, np.:
    - źródło danych,
    - liczba węzłów,
    - liczba klientów,
    - penalty_lambda.
    """

    full_route = [0] + route + [0]

    row = {}

    if metadata is not None:
        row.update(metadata)

    row.update(
        {
            "method": method_name,
            "route": " -> ".join(str(city_id) for city_id in full_route),
            "distance": evaluation["distance"],
            "total_waiting_time": evaluation["total_waiting_time"],
            "total_lateness": evaluation["total_lateness"],
            "objective": evaluation["objective"],
            "finish_time": evaluation["finish_time"],
        }
    )

    return row


def save_results_summary(
    rows: list[dict[str, Any]],
    save_path: str | Path,
) -> None:
    """
    Zapisuje podsumowanie wyników do pliku CSV.
    """

    save_path = Path(save_path)
    ensure_parent_dir(save_path)

    df = pd.DataFrame(rows)

    df = df.sort_values(
        by="objective",
        ascending=True,
    ).reset_index(drop=True)

    df.to_csv(
        save_path,
        index=False,
        encoding="utf-8",
    )