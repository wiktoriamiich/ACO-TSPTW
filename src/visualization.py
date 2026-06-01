from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from src.instance import TSPTWInstance


def ensure_parent_dir(path: str | Path) -> None:
    """
    Tworzy katalog nadrzędny dla pliku, jeżeli jeszcze nie istnieje.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def _apply_common_style(ax) -> None:
    """
    Wspólne ustawienia stylu wykresów.
    """

    ax.grid(True, alpha=0.22, linewidth=0.8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_alpha(0.35)
    ax.spines["bottom"].set_alpha(0.35)

    ax.tick_params(axis="both", which="major", labelsize=9)


def _save_or_show(save_path: str | Path | None, show: bool) -> None:
    """
    Zapisuje wykres do pliku albo wyświetla go na ekranie.
    """

    if save_path is not None:
        ensure_parent_dir(save_path)
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

    if show:
        plt.show()

    plt.close()


def _route_metrics_text(instance: TSPTWInstance, route: list[int]) -> str:
    evaluation = instance.evaluate_route(route)

    return (
        f"Funkcja celu: {evaluation['objective']:.2f}   |   "
        f"Długość: {evaluation['distance']:.2f}   |   "
        f"Spóźnienia: {evaluation['total_lateness']:.2f}   |   "
        f"Oczekiwanie: {evaluation['total_waiting_time']:.2f}"
    )


def plot_route(
    instance: TSPTWInstance,
    route: list[int],
    title: str,
    save_path: str | Path | None = None,
    show: bool = False,
    show_arrows: bool = True,
) -> None:
    """
    Rysuje trasę:
        depot -> klienci -> depot

    Wykres jest przygotowany w stylu bardziej raportowym:
    - depot jest wyróżniony,
    - klienci są opisani numerami,
    - kierunek trasy może być pokazany strzałkami,
    - pod tytułem pokazane są podstawowe metryki rozwiązania.
    """

    full_route = [0] + route + [0]

    x_values = np.array([instance.cities[city_id].x for city_id in full_route])
    y_values = np.array([instance.cities[city_id].y for city_id in full_route])

    fig, ax = plt.subplots(figsize=(10, 7))

    route_color = "#2F6690"
    customer_color = "#F7F9FB"
    depot_color = "#D95D39"
    edge_color = "#1F2933"

    # Krawędzie trasy.
    if show_arrows:
        for i in range(len(full_route) - 1):
            start = (x_values[i], y_values[i])
            end = (x_values[i + 1], y_values[i + 1])

            arrow = FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.6,
                color=route_color,
                alpha=0.82,
                shrinkA=8,
                shrinkB=8,
                zorder=1,
            )

            ax.add_patch(arrow)
    else:
        ax.plot(
            x_values,
            y_values,
            linewidth=1.8,
            color=route_color,
            alpha=0.85,
            zorder=1,
        )

    # Klienci.
    customer_x = [city.x for city in instance.cities if city.id != 0]
    customer_y = [city.y for city in instance.cities if city.id != 0]

    ax.scatter(
        customer_x,
        customer_y,
        s=90,
        color=customer_color,
        edgecolor=edge_color,
        linewidth=1.2,
        zorder=3,
        label="Klienci",
    )

    # Depot.
    depot = instance.cities[0]

    ax.scatter(
        depot.x,
        depot.y,
        s=180,
        marker="s",
        color=depot_color,
        edgecolor=edge_color,
        linewidth=1.4,
        zorder=4,
        label="Depot",
    )

    # Etykiety miast.
    for city in instance.cities:
        if city.id == 0:
            label = "D"
            text_color = "white"
            bbox_color = depot_color
        else:
            label = str(city.id)
            text_color = edge_color
            bbox_color = "white"

        ax.text(
            city.x,
            city.y,
            label,
            fontsize=8.5,
            ha="center",
            va="center",
            color=text_color,
            zorder=5,
            bbox=dict(
                boxstyle="circle,pad=0.22",
                facecolor=bbox_color,
                edgecolor="none",
                alpha=0.88,
            ),
        )

    metrics = _route_metrics_text(instance, route)

    ax.set_title(
        f"{title}\n{metrics}",
        fontsize=13,
        fontweight="bold",
        pad=16,
    )

    ax.set_xlabel("Współrzędna X", fontsize=10)
    ax.set_ylabel("Współrzędna Y", fontsize=10)

    ax.legend(
        loc="best",
        frameon=True,
        framealpha=0.9,
        fontsize=9,
    )

    ax.set_aspect("equal", adjustable="datalim")
    _apply_common_style(ax)

    plt.tight_layout()
    _save_or_show(save_path, show)


def plot_convergence(
    history: dict[str, list[float]],
    title: str,
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """
    Rysuje wykres zbieżności funkcji celu.
    """

    if not history["global_best_objective"]:
        raise ValueError("Historia algorytmu jest pusta. Nie można narysować wykresu.")

    iterations = np.arange(1, len(history["global_best_objective"]) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        iterations,
        history["mean_objective"],
        label="Średni wynik w iteracji",
        linewidth=1.4,
        linestyle="--",
        color="#9AA5B1",
        alpha=0.85,
    )

    ax.plot(
        iterations,
        history["iteration_best_objective"],
        label="Najlepszy wynik w iteracji",
        linewidth=1.6,
        color="#2F80ED",
        alpha=0.75,
    )

    ax.plot(
        iterations,
        history["global_best_objective"],
        label="Najlepszy wynik globalny",
        linewidth=2.4,
        color="#D95D39",
    )

    best_value = min(history["global_best_objective"])
    best_iteration = history["global_best_objective"].index(best_value) + 1

    ax.scatter(
        [best_iteration],
        [best_value],
        s=70,
        color="#D95D39",
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )

    ax.annotate(
        f"Najlepszy: {best_value:.2f}",
        xy=(best_iteration, best_value),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=9,
        color="#333333",
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Iteracja", fontsize=10)
    ax.set_ylabel("Wartość funkcji celu", fontsize=10)

    ax.legend(
        loc="best",
        frameon=True,
        framealpha=0.9,
        fontsize=9,
    )

    _apply_common_style(ax)

    plt.tight_layout()
    _save_or_show(save_path, show)


def plot_lateness_convergence(
    history: dict[str, list[float]],
    title: str,
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """
    Rysuje zmianę sumy spóźnień w kolejnych iteracjach.
    """

    if not history["global_best_lateness"]:
        raise ValueError("Historia algorytmu jest pusta. Nie można narysować wykresu.")

    iterations = np.arange(1, len(history["global_best_lateness"]) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        iterations,
        history["iteration_best_lateness"],
        label="Spóźnienie najlepszej trasy w iteracji",
        linewidth=1.6,
        color="#2F80ED",
        alpha=0.75,
    )

    ax.plot(
        iterations,
        history["global_best_lateness"],
        label="Spóźnienie najlepszej trasy globalnej",
        linewidth=2.4,
        color="#D95D39",
    )

    best_value = min(history["global_best_lateness"])
    best_iteration = history["global_best_lateness"].index(best_value) + 1

    ax.scatter(
        [best_iteration],
        [best_value],
        s=70,
        color="#D95D39",
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )

    ax.annotate(
        f"Najmniejsze spóźnienie: {best_value:.2f}",
        xy=(best_iteration, best_value),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=9,
        color="#333333",
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Iteracja", fontsize=10)
    ax.set_ylabel("Suma spóźnień", fontsize=10)

    ax.legend(
        loc="best",
        frameon=True,
        framealpha=0.9,
        fontsize=9,
    )

    _apply_common_style(ax)

    plt.tight_layout()
    _save_or_show(save_path, show)


def plot_pheromone_map(
    instance: TSPTWInstance,
    pheromone_matrix: np.ndarray,
    title: str,
    save_path: str | Path | None = None,
    show: bool = False,
    max_edges: int = 80,
) -> None:
    """
    Rysuje mapę feromonów.

    Pokazywane są tylko najsilniejsze krawędzie, aby wykres nie był przeładowany.
    Dla benchmarków bez współrzędnych jest to wizualizacja schematyczna,
    ponieważ współrzędne są generowane pomocniczo.
    """

    matrix = np.asarray(pheromone_matrix, dtype=float)

    if matrix.shape != (instance.n_cities, instance.n_cities):
        raise ValueError(
            "Macierz feromonów ma rozmiar niezgodny z liczbą miast w instancji."
        )

    edges = []

    for i in range(instance.n_cities):
        for j in range(instance.n_cities):
            if i != j and matrix[i, j] > 0:
                edges.append((i, j, matrix[i, j]))

    if not edges:
        raise ValueError("Macierz feromonów nie zawiera dodatnich wartości.")

    edges = sorted(edges, key=lambda item: item[2], reverse=True)
    edges = edges[:max_edges]

    pheromone_values = np.array([edge[2] for edge in edges])
    min_pheromone = float(pheromone_values.min())
    max_pheromone = float(pheromone_values.max())

    fig, ax = plt.subplots(figsize=(10, 7))

    for city_a, city_b, value in edges:
        start_city = instance.cities[city_a]
        end_city = instance.cities[city_b]

        if max_pheromone > min_pheromone:
            strength = (value - min_pheromone) / (max_pheromone - min_pheromone)
        else:
            strength = 1.0

        linewidth = 0.5 + 3.2 * strength
        alpha = 0.18 + 0.65 * strength

        arrow = FancyArrowPatch(
            (start_city.x, start_city.y),
            (end_city.x, end_city.y),
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=linewidth,
            color="#2F6690",
            alpha=alpha,
            shrinkA=8,
            shrinkB=8,
            zorder=1,
        )

        ax.add_patch(arrow)

    customer_x = [city.x for city in instance.cities if city.id != 0]
    customer_y = [city.y for city in instance.cities if city.id != 0]

    ax.scatter(
        customer_x,
        customer_y,
        s=85,
        color="#F7F9FB",
        edgecolor="#1F2933",
        linewidth=1.2,
        zorder=3,
        label="Klienci",
    )

    depot = instance.cities[0]

    ax.scatter(
        depot.x,
        depot.y,
        s=180,
        marker="s",
        color="#D95D39",
        edgecolor="#1F2933",
        linewidth=1.4,
        zorder=4,
        label="Depot",
    )

    for city in instance.cities:
        label = "D" if city.id == 0 else str(city.id)

        ax.text(
            city.x,
            city.y,
            label,
            fontsize=8.5,
            ha="center",
            va="center",
            color="white" if city.id == 0 else "#1F2933",
            zorder=5,
        )

    ax.set_title(
        f"{title}\nPokazano {len(edges)} najsilniejszych krawędzi feromonowych",
        fontsize=13,
        fontweight="bold",
        pad=16,
    )

    ax.set_xlabel("Współrzędna X", fontsize=10)
    ax.set_ylabel("Współrzędna Y", fontsize=10)

    ax.legend(
        loc="best",
        frameon=True,
        framealpha=0.9,
        fontsize=9,
    )

    ax.set_aspect("equal", adjustable="datalim")
    _apply_common_style(ax)

    plt.tight_layout()
    _save_or_show(save_path, show)