from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.aco import AntColonyOptimizer
from src.baselines import (
    nearest_neighbor_distance,
    nearest_neighbor_time_aware,
    random_route,
)
from src.instance import TSPTWInstance
from src.visualization import (
    plot_convergence,
    plot_lateness_convergence,
    plot_pheromone_map,
    plot_route,
)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def evaluate_method(
    method_name: str,
    route_builder: Callable[[], list[int]],
    instance: TSPTWInstance,
    instance_seed: int,
    n_customers: int,
    method_type: str,
    description: str,
) -> dict[str, Any]:
    start_time = time.perf_counter()

    route = route_builder()
    evaluation = instance.evaluate_route(route)

    end_time = time.perf_counter()

    return {
        "method": method_name,
        "method_type": method_type,
        "description": description,
        "instance_seed": instance_seed,
        "n_customers": n_customers,
        "objective": evaluation["objective"],
        "distance": evaluation["distance"],
        "total_lateness": evaluation["total_lateness"],
        "total_waiting_time": evaluation["total_waiting_time"],
        "finish_time": evaluation["finish_time"],
        "runtime_seconds": end_time - start_time,
        "route": route,
    }


def run_aco_variant(
    instance: TSPTWInstance,
    seed: int,
    gamma: float,
    elitist_weight: float,
    use_2opt: bool,
    n_ants: int,
    n_iterations: int,
    two_opt_max_iterations: int,
) -> list[int]:
    optimizer = AntColonyOptimizer(
        instance=instance,
        n_ants=n_ants,
        n_iterations=n_iterations,
        alpha=1.0,
        beta=3.0,
        gamma=gamma,
        rho=0.4,
        q=100.0,
        initial_pheromone=1.0,
        elitist_weight=elitist_weight,
        use_2opt=use_2opt,
        local_search_probability=1.0 if use_2opt else 0.0,
        two_opt_max_iterations=two_opt_max_iterations,
        seed=seed,
    )

    best_route, _, _ = optimizer.run()
    return best_route


def run_method_comparison(
    n_customers: int = 20,
    n_instances: int = 5,
    penalty_lambda: float = 10.0,
    n_ants: int = 25,
    n_iterations: int = 80,
    two_opt_max_iterations: int = 25,
    output_dir: str | Path = "results/tables",
) -> pd.DataFrame:
    """
    Porównuje metody bazowe oraz kolejne warianty algorytmu mrówkowego.

    Najważniejsze warianty ACO:
    - Basic ACO:
        klasyczny ACO oparty o feromon i odległość,
        bez heurystyki czasowej, bez elitaryzmu i bez 2-opt.

    - ACO + time heuristic:
        ACO rozszerzony o składnik czasowy w regule przejścia.

    - ACO + time heuristic + elitism:
        dodatkowo wzmacnia najlepszą globalnie trasę.

    - Hybrid ACO + time heuristic + elitism + 2-opt:
        pełny proponowany algorytm hybrydowy.
    """

    ensure_dir(output_dir)

    all_results: list[dict[str, Any]] = []

    for instance_seed in range(n_instances):
        print(f"Instancja {instance_seed + 1}/{n_instances}")

        instance = TSPTWInstance.random(
            n_customers=n_customers,
            seed=instance_seed,
            penalty_lambda=penalty_lambda,
        )

        all_results.append(
            evaluate_method(
                method_name="Random",
                method_type="baseline",
                description="Losowa poprawna trasa.",
                route_builder=lambda instance=instance, seed=instance_seed: random_route(
                    instance,
                    seed=seed,
                ),
                instance=instance,
                instance_seed=instance_seed,
                n_customers=n_customers,
            )
        )

        all_results.append(
            evaluate_method(
                method_name="Nearest Neighbor",
                method_type="baseline",
                description="Heurystyka zachłanna wybierająca najbliższe nieodwiedzone miasto.",
                route_builder=lambda instance=instance: nearest_neighbor_distance(
                    instance
                ),
                instance=instance,
                instance_seed=instance_seed,
                n_customers=n_customers,
            )
        )

        all_results.append(
            evaluate_method(
                method_name="Time-aware Nearest Neighbor",
                method_type="baseline",
                description="Heurystyka zachłanna uwzględniająca odległość, oczekiwanie i spóźnienie.",
                route_builder=lambda instance=instance: nearest_neighbor_time_aware(
                    instance
                ),
                instance=instance,
                instance_seed=instance_seed,
                n_customers=n_customers,
            )
        )

        all_results.append(
            evaluate_method(
                method_name="Basic ACO",
                method_type="aco_variant",
                description="Klasyczny ACO: feromon + heurystyka odległości, bez heurystyki czasowej, bez elitaryzmu, bez 2-opt.",
                route_builder=lambda instance=instance, seed=instance_seed: run_aco_variant(
                    instance=instance,
                    seed=seed,
                    gamma=0.0,
                    elitist_weight=0.0,
                    use_2opt=False,
                    n_ants=n_ants,
                    n_iterations=n_iterations,
                    two_opt_max_iterations=two_opt_max_iterations,
                ),
                instance=instance,
                instance_seed=instance_seed,
                n_customers=n_customers,
            )
        )

        all_results.append(
            evaluate_method(
                method_name="ACO + time heuristic",
                method_type="aco_variant",
                description="ACO z dodatkowym składnikiem czasowym w regule wyboru kolejnego miasta.",
                route_builder=lambda instance=instance, seed=instance_seed: run_aco_variant(
                    instance=instance,
                    seed=seed,
                    gamma=2.0,
                    elitist_weight=0.0,
                    use_2opt=False,
                    n_ants=n_ants,
                    n_iterations=n_iterations,
                    two_opt_max_iterations=two_opt_max_iterations,
                ),
                instance=instance,
                instance_seed=instance_seed,
                n_customers=n_customers,
            )
        )

        all_results.append(
            evaluate_method(
                method_name="ACO + time heuristic + elitism",
                method_type="aco_variant",
                description="ACO z heurystyką czasową i elitarnym wzmacnianiem najlepszej globalnej trasy.",
                route_builder=lambda instance=instance, seed=instance_seed: run_aco_variant(
                    instance=instance,
                    seed=seed,
                    gamma=2.0,
                    elitist_weight=2.0,
                    use_2opt=False,
                    n_ants=n_ants,
                    n_iterations=n_iterations,
                    two_opt_max_iterations=two_opt_max_iterations,
                ),
                instance=instance,
                instance_seed=instance_seed,
                n_customers=n_customers,
            )
        )

        all_results.append(
            evaluate_method(
                method_name="Hybrid ACO + time heuristic + elitism + 2-opt",
                method_type="aco_variant",
                description="Pełny proponowany algorytm: ACO z heurystyką czasową, elitaryzmem i lokalnym przeszukiwaniem 2-opt.",
                route_builder=lambda instance=instance, seed=instance_seed: run_aco_variant(
                    instance=instance,
                    seed=seed,
                    gamma=2.0,
                    elitist_weight=2.0,
                    use_2opt=True,
                    n_ants=n_ants,
                    n_iterations=n_iterations,
                    two_opt_max_iterations=two_opt_max_iterations,
                ),
                instance=instance,
                instance_seed=instance_seed,
                n_customers=n_customers,
            )
        )

    results_df = pd.DataFrame(all_results)

    raw_path = Path(output_dir) / "method_comparison_raw.csv"
    summary_path = Path(output_dir) / "method_comparison_summary.csv"

    results_df.to_csv(raw_path, index=False)

    summary_df = summarize_results(results_df)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nZapisano wyniki szczegółowe: {raw_path}")
    print(f"Zapisano podsumowanie:       {summary_path}")

    return results_df


def run_dumas_method_comparison(
    instance_patterns: list[str] | None = None,
    penalty_lambda: float = 10.0,
    n_ants: int = 20,
    n_iterations: int = 50,
    two_opt_max_iterations: int = 15,
    output_dir: str | Path = "results/base/tables",
) -> pd.DataFrame:
    """
    Porownuje metody bazowe i ACO na instancjach benchmarkowych Dumas.

    Domyslnie uzywane sa mniejsze instancje:
    - n20w20.001-005.txt,
    - n40w20.001-005.txt.

    Taki zestaw daje szybki, powtarzalny eksperyment do sprawozdania.
    """

    if instance_patterns is None:
        instance_patterns = [
            "n20w20.*.txt",
            "n40w20.*.txt",
        ]

    ensure_dir(output_dir)

    project_root = Path(__file__).resolve().parents[1]
    dumas_dir = project_root / "data" / "Dumas"

    instance_paths: list[Path] = []

    for pattern in instance_patterns:
        instance_paths.extend(sorted(dumas_dir.glob(pattern)))

    if not instance_paths:
        raise FileNotFoundError(
            "Nie znaleziono instancji Dumas dla wzorcow: "
            f"{instance_patterns}. Sprawdz katalog: {dumas_dir}"
        )

    all_results: list[dict[str, Any]] = []

    for instance_index, instance_path in enumerate(instance_paths):
        print(
            f"Instancja Dumas {instance_index + 1}/{len(instance_paths)}: "
            f"{instance_path.name}"
        )

        instance = TSPTWInstance.from_lib_file(
            path=instance_path,
            penalty_lambda=penalty_lambda,
        )

        metadata = {
            "instance": instance_path.name,
            "instance_family": "Dumas",
            "penalty_lambda": penalty_lambda,
        }

        all_results.append(
            evaluate_dumas_method(
                method_name="Random",
                method_type="baseline",
                description="Losowa poprawna trasa.",
                route_builder=lambda instance=instance, instance_index=instance_index: random_route(
                    instance,
                    seed=1000 + instance_index,
                ),
                instance=instance,
                metadata=metadata,
            )
        )

        all_results.append(
            evaluate_dumas_method(
                method_name="Nearest Neighbor",
                method_type="baseline",
                description="Heurystyka zachlanna wybierajaca najblizsze nieodwiedzone miasto.",
                route_builder=lambda instance=instance: nearest_neighbor_distance(
                    instance
                ),
                instance=instance,
                metadata=metadata,
            )
        )

        all_results.append(
            evaluate_dumas_method(
                method_name="Time-aware Nearest Neighbor",
                method_type="baseline",
                description="Heurystyka zachlanna uwzgledniajaca odleglosc, oczekiwanie i spoznienie.",
                route_builder=lambda instance=instance: nearest_neighbor_time_aware(
                    instance
                ),
                instance=instance,
                metadata=metadata,
            )
        )

        all_results.append(
            evaluate_dumas_method(
                method_name="ACO",
                method_type="aco_variant",
                description="ACO z heurystyka czasowa i elitarnym wzmacnianiem najlepszej trasy.",
                route_builder=lambda instance=instance, instance_index=instance_index: run_aco_variant(
                    instance=instance,
                    seed=2000 + instance_index,
                    gamma=2.0,
                    elitist_weight=2.0,
                    use_2opt=False,
                    n_ants=n_ants,
                    n_iterations=n_iterations,
                    two_opt_max_iterations=two_opt_max_iterations,
                ),
                instance=instance,
                metadata=metadata,
            )
        )

        all_results.append(
            evaluate_dumas_method(
                method_name="ACO + 2-opt",
                method_type="aco_variant",
                description="Hybrydowy ACO z heurystyka czasowa, elitaryzmem i lokalnym przeszukiwaniem 2-opt.",
                route_builder=lambda instance=instance, instance_index=instance_index: run_aco_variant(
                    instance=instance,
                    seed=2000 + instance_index,
                    gamma=2.0,
                    elitist_weight=2.0,
                    use_2opt=True,
                    n_ants=n_ants,
                    n_iterations=n_iterations,
                    two_opt_max_iterations=two_opt_max_iterations,
                ),
                instance=instance,
                metadata=metadata,
            )
        )

    results_df = pd.DataFrame(all_results)

    raw_path = Path(output_dir) / "dumas_method_comparison_raw.csv"
    summary_path = Path(output_dir) / "dumas_method_comparison_summary.csv"

    results_df.to_csv(raw_path, index=False)

    summary_df = summarize_dumas_results(results_df)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nZapisano wyniki szczegolowe: {raw_path}")
    print(f"Zapisano podsumowanie:       {summary_path}")

    return results_df


def evaluate_dumas_method(
    method_name: str,
    route_builder: Callable[[], list[int]],
    instance: TSPTWInstance,
    metadata: dict[str, Any],
    method_type: str,
    description: str,
) -> dict[str, Any]:
    start_time = time.perf_counter()

    route = route_builder()
    evaluation = instance.evaluate_route(route)

    end_time = time.perf_counter()

    row = {
        "method": method_name,
        "method_type": method_type,
        "description": description,
        "n_nodes": instance.n_cities,
        "n_customers": instance.n_cities - 1,
        "objective": evaluation["objective"],
        "distance": evaluation["distance"],
        "total_lateness": evaluation["total_lateness"],
        "total_waiting_time": evaluation["total_waiting_time"],
        "finish_time": evaluation["finish_time"],
        "runtime_seconds": end_time - start_time,
        "route": route,
    }

    row.update(metadata)

    return row


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results_df.groupby(["method", "method_type"])
        .agg(
            objective_mean=("objective", "mean"),
            objective_min=("objective", "min"),
            objective_std=("objective", "std"),
            distance_mean=("distance", "mean"),
            lateness_mean=("total_lateness", "mean"),
            waiting_mean=("total_waiting_time", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
        .sort_values("objective_mean")
    )

    return summary


def summarize_dumas_results(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results_df.groupby(["n_customers", "method", "method_type"])
        .agg(
            objective_mean=("objective", "mean"),
            objective_min=("objective", "min"),
            objective_std=("objective", "std"),
            distance_mean=("distance", "mean"),
            lateness_mean=("total_lateness", "mean"),
            waiting_mean=("total_waiting_time", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
    )

    nearest_neighbor = (
        summary[summary["method"] == "Nearest Neighbor"][
            ["n_customers", "objective_mean"]
        ]
        .rename(columns={"objective_mean": "nearest_neighbor_objective_mean"})
    )

    summary = summary.merge(
        nearest_neighbor,
        on="n_customers",
        how="left",
    )

    summary["improvement_vs_nearest_neighbor_percent"] = (
        100.0
        * (
            summary["nearest_neighbor_objective_mean"]
            - summary["objective_mean"]
        )
        / summary["nearest_neighbor_objective_mean"]
    )

    summary = summary.drop(
        columns=["nearest_neighbor_objective_mean"]
    ).sort_values(["n_customers", "objective_mean"])

    return summary


def plot_dumas_objective_boxplot(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/dumas_objective_boxplot.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    methods = _ordered_methods(results_df)
    data = [
        results_df.loc[results_df["method"] == method, "objective"]
        for method in methods
    ]

    plt.figure(figsize=(12, 7))
    plt.boxplot(
        data,
        labels=methods,
        patch_artist=True,
        showmeans=True,
    )
    plt.title("Dumas: rozklad wartosci funkcji celu")
    plt.xlabel("Metoda")
    plt.ylabel("Funkcja celu")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_distance_lateness_scatter(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/dumas_distance_vs_lateness.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    methods = _ordered_methods(results_df)
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))

    plt.figure(figsize=(10, 7))

    for method, color in zip(methods, colors):
        method_rows = results_df[results_df["method"] == method]
        plt.scatter(
            method_rows["distance"],
            method_rows["total_lateness"],
            s=70,
            alpha=0.78,
            label=method,
            color=color,
            edgecolors="white",
            linewidths=0.7,
        )

    plt.title("Dumas: kompromis miedzy dlugoscia trasy a spoznieniami")
    plt.xlabel("Dlugosc trasy")
    plt.ylabel("Suma spoznien")
    plt.yscale("symlog", linthresh=1)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_improvement_heatmap(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/dumas_improvement_heatmap.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_results(results_df)
    heatmap_data = summary_df.pivot(
        index="n_customers",
        columns="method",
        values="improvement_vs_nearest_neighbor_percent",
    )

    methods = [
        method
        for method in _ordered_methods(results_df)
        if method in heatmap_data.columns
    ]
    heatmap_data = heatmap_data[methods]

    fig, ax = plt.subplots(figsize=(12, 5))
    image = ax.imshow(heatmap_data.values, cmap="RdYlGn", aspect="auto")

    ax.set_title("Dumas: poprawa wzgledem Nearest Neighbor [%]")
    ax.set_xlabel("Metoda")
    ax.set_ylabel("Liczba klientow")
    ax.set_xticks(np.arange(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)

    for row_index in range(heatmap_data.shape[0]):
        for col_index in range(heatmap_data.shape[1]):
            value = heatmap_data.iloc[row_index, col_index]
            ax.text(
                col_index,
                row_index,
                f"{value:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )

    fig.colorbar(image, ax=ax, label="Poprawa [%]")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_runtime_by_size(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/dumas_runtime_by_size.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = (
        results_df.groupby(["n_customers", "method"])
        .agg(runtime_mean=("runtime_seconds", "mean"))
        .reset_index()
    )

    plt.figure(figsize=(10, 6))

    for method in _ordered_methods(results_df):
        method_rows = summary_df[summary_df["method"] == method]
        plt.plot(
            method_rows["n_customers"],
            method_rows["runtime_mean"],
            marker="o",
            linewidth=2,
            label=method,
        )

    plt.title("Dumas: sredni czas dzialania wzgledem liczby klientow")
    plt.xlabel("Liczba klientow")
    plt.ylabel("Sredni czas dzialania [s]")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_representative_aco_diagnostics(
    instance_filename: str = "n20w20.001.txt",
    penalty_lambda: float = 10.0,
    n_ants: int = 20,
    n_iterations: int = 50,
    two_opt_max_iterations: int = 15,
    output_dir: str | Path = "results/plots",
) -> None:
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    project_root = Path(__file__).resolve().parents[1]
    instance_path = project_root / "data" / "Dumas" / instance_filename

    instance = TSPTWInstance.from_lib_file(
        path=instance_path,
        penalty_lambda=penalty_lambda,
    )

    optimizer = AntColonyOptimizer(
        instance=instance,
        n_ants=n_ants,
        n_iterations=n_iterations,
        alpha=1.0,
        beta=3.0,
        gamma=2.0,
        rho=0.4,
        q=100.0,
        initial_pheromone=1.0,
        elitist_weight=2.0,
        use_2opt=True,
        local_search_probability=1.0,
        two_opt_max_iterations=two_opt_max_iterations,
        seed=2000,
    )

    best_route, _, history = optimizer.run()
    nearest_neighbor_route = nearest_neighbor_distance(instance)

    stem = instance_filename.replace(".txt", "")

    plot_convergence(
        history=history,
        title=f"Dumas {stem}: zbieznosc ACO + 2-opt",
        save_path=output_dir / f"dumas_{stem}_aco_convergence.png",
        show=False,
    )

    plot_lateness_convergence(
        history=history,
        title=f"Dumas {stem}: zmiana sumy spoznien",
        save_path=output_dir / f"dumas_{stem}_aco_lateness_convergence.png",
        show=False,
    )

    plot_pheromone_map(
        instance=instance,
        pheromone_matrix=optimizer.pheromone_matrix,
        title=f"Dumas {stem}: mapa feromonow ACO + 2-opt",
        save_path=output_dir / f"dumas_{stem}_aco_pheromone_map.png",
        show=False,
    )

    plot_route(
        instance=instance,
        route=nearest_neighbor_route,
        title=f"Dumas {stem}: trasa Nearest Neighbor",
        save_path=output_dir / f"dumas_{stem}_route_nearest_neighbor.png",
        show=False,
    )

    plot_route(
        instance=instance,
        route=best_route,
        title=f"Dumas {stem}: trasa ACO + 2-opt",
        save_path=output_dir / f"dumas_{stem}_route_aco_2opt.png",
        show=False,
    )


def plot_dumas_extra_charts(results_df: pd.DataFrame) -> None:
    plots_dir = Path("results/base/plots")

    plot_dumas_objective_boxplot(
        results_df,
        save_path=plots_dir / "dumas_objective_boxplot.png",
    )
    plot_dumas_distance_lateness_scatter(
        results_df,
        save_path=plots_dir / "dumas_distance_vs_lateness.png",
    )
    plot_dumas_improvement_heatmap(
        results_df,
        save_path=plots_dir / "dumas_improvement_heatmap.png",
    )
    plot_dumas_runtime_by_size(
        results_df,
        save_path=plots_dir / "dumas_runtime_by_size.png",
    )
    plot_dumas_representative_aco_diagnostics(
        output_dir=plots_dir,
    )


def run_dumas_iteration_experiment(
    iteration_values: list[int] | None = None,
    instance_patterns: list[str] | None = None,
    penalty_lambda: float = 10.0,
    n_ants: int = 20,
    output_dir: str | Path = "results/iter/tables",
) -> pd.DataFrame:
    """
    Bada wplyw liczby iteracji ACO na jakosc rozwiazan dla instancji Dumas.

    Eksperyment uzywa tego samego wariantu ACO co bazowe porownanie metod.
    Zmieniana jest tylko liczba iteracji, dzieki czemu wynik dla 50 iteracji
    jest bezposrednio porownywalny z bazowym ACO.
    """

    if iteration_values is None:
        iteration_values = [10, 25, 50, 100]

    if instance_patterns is None:
        instance_patterns = [
            "n20w20.*.txt",
            "n40w20.*.txt",
        ]

    ensure_dir(output_dir)

    project_root = Path(__file__).resolve().parents[1]
    dumas_dir = project_root / "data" / "Dumas"

    instance_paths: list[Path] = []

    for pattern in instance_patterns:
        instance_paths.extend(sorted(dumas_dir.glob(pattern)))

    if not instance_paths:
        raise FileNotFoundError(
            "Nie znaleziono instancji Dumas dla wzorcow: "
            f"{instance_patterns}. Sprawdz katalog: {dumas_dir}"
        )

    all_results: list[dict[str, Any]] = []

    for iteration_count in iteration_values:
        print(f"\nLiczba iteracji ACO: {iteration_count}")

        for instance_index, instance_path in enumerate(instance_paths):
            print(
                f"  Instancja {instance_index + 1}/{len(instance_paths)}: "
                f"{instance_path.name}"
            )

            instance = TSPTWInstance.from_lib_file(
                path=instance_path,
                penalty_lambda=penalty_lambda,
            )

            optimizer = AntColonyOptimizer(
                instance=instance,
                n_ants=n_ants,
                n_iterations=iteration_count,
                alpha=1.0,
                beta=3.0,
                gamma=2.0,
                rho=0.4,
                q=100.0,
                initial_pheromone=1.0,
                elitist_weight=2.0,
                use_2opt=False,
                local_search_probability=0.0,
                two_opt_max_iterations=0,
                seed=2000 + instance_index,
            )

            start_time = time.perf_counter()
            best_route, best_evaluation, history = optimizer.run()
            end_time = time.perf_counter()

            all_results.append(
                {
                    "experiment": "iteration_count",
                    "instance": instance_path.name,
                    "instance_family": "Dumas",
                    "n_nodes": instance.n_cities,
                    "n_customers": instance.n_cities - 1,
                    "penalty_lambda": penalty_lambda,
                    "n_ants": n_ants,
                    "n_iterations": iteration_count,
                    "use_2opt": False,
                    "local_search_probability": 0.0,
                    "two_opt_max_iterations": 0,
                    "objective": best_evaluation["objective"],
                    "distance": best_evaluation["distance"],
                    "total_lateness": best_evaluation["total_lateness"],
                    "total_waiting_time": best_evaluation["total_waiting_time"],
                    "finish_time": best_evaluation["finish_time"],
                    "runtime_seconds": end_time - start_time,
                    "best_route": best_route,
                    "final_global_best_objective": history[
                        "global_best_objective"
                    ][-1],
                }
            )

    results_df = pd.DataFrame(all_results)

    raw_path = Path(output_dir) / "dumas_iteration_experiment_raw.csv"
    summary_path = Path(output_dir) / "dumas_iteration_experiment_summary.csv"

    results_df.to_csv(raw_path, index=False)

    summary_df = summarize_dumas_iteration_results(results_df)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nZapisano wyniki szczegolowe: {raw_path}")
    print(f"Zapisano podsumowanie:       {summary_path}")

    return results_df


def summarize_dumas_iteration_results(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results_df.groupby(["n_customers", "n_iterations"])
        .agg(
            objective_mean=("objective", "mean"),
            objective_min=("objective", "min"),
            objective_std=("objective", "std"),
            distance_mean=("distance", "mean"),
            lateness_mean=("total_lateness", "mean"),
            waiting_mean=("total_waiting_time", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
        .sort_values(["n_customers", "n_iterations"])
    )

    return summary


def plot_dumas_iteration_objective(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/iter/plots/dumas_iteration_objective.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_iteration_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.errorbar(
            rows["n_iterations"],
            rows["objective_mean"],
            yerr=rows["objective_std"],
            marker="o",
            linewidth=2,
            capsize=4,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: wplyw liczby iteracji na funkcje celu")
    plt.xlabel("Liczba iteracji ACO")
    plt.ylabel("Srednia wartosc funkcji celu")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_iteration_lateness(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/iter/plots/dumas_iteration_lateness.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_iteration_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.plot(
            rows["n_iterations"],
            rows["lateness_mean"],
            marker="o",
            linewidth=2,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: wplyw liczby iteracji na srednie spoznienia")
    plt.xlabel("Liczba iteracji ACO")
    plt.ylabel("Srednia suma spoznien")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_iteration_runtime(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/iter/plots/dumas_iteration_runtime.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_iteration_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.plot(
            rows["n_iterations"],
            rows["runtime_mean"],
            marker="o",
            linewidth=2,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: wplyw liczby iteracji na czas dzialania")
    plt.xlabel("Liczba iteracji ACO")
    plt.ylabel("Sredni czas dzialania [s]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_iteration_boxplot(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/iter/plots/dumas_iteration_boxplot.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    iteration_values = sorted(results_df["n_iterations"].unique())
    data = [
        results_df.loc[
            results_df["n_iterations"] == iteration_count,
            "objective",
        ]
        for iteration_count in iteration_values
    ]

    plt.figure(figsize=(10, 6))
    plt.boxplot(
        data,
        labels=[str(value) for value in iteration_values],
        patch_artist=True,
        showmeans=True,
    )
    plt.title("Dumas: rozklad funkcji celu dla roznych liczb iteracji")
    plt.xlabel("Liczba iteracji ACO")
    plt.ylabel("Funkcja celu")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_iteration_charts(results_df: pd.DataFrame) -> None:
    plots_dir = Path("results/iter/plots")

    plot_dumas_iteration_objective(
        results_df,
        save_path=plots_dir / "dumas_iteration_objective.png",
    )
    plot_dumas_iteration_lateness(
        results_df,
        save_path=plots_dir / "dumas_iteration_lateness.png",
    )
    plot_dumas_iteration_runtime(
        results_df,
        save_path=plots_dir / "dumas_iteration_runtime.png",
    )
    plot_dumas_iteration_boxplot(
        results_df,
        save_path=plots_dir / "dumas_iteration_boxplot.png",
    )


def run_dumas_parameter_experiment(
    alpha_values: list[float] | None = None,
    beta_values: list[float] | None = None,
    rho_values: list[float] | None = None,
    instance_patterns: list[str] | None = None,
    penalty_lambda: float = 10.0,
    n_ants: int = 20,
    n_iterations: int = 50,
    two_opt_max_iterations: int = 15,
    output_dir: str | Path = "results/params/tables",
) -> pd.DataFrame:
    """
    Bada wplyw parametrow alpha, beta i rho na jakosc rozwiazan ACO.

    Eksperyment typu one-factor-at-a-time:
    - alpha zmienia sile feromonu,
    - beta zmienia sile heurystyki odleglosci,
    - rho zmienia tempo parowania feromonu.

    Pozostale parametry sa utrzymywane na poziomie bazowym.
    """

    if alpha_values is None:
        alpha_values = [0.5, 1.0, 2.0]

    if beta_values is None:
        beta_values = [1.0, 3.0, 5.0]

    if rho_values is None:
        rho_values = [0.2, 0.4, 0.6]

    if instance_patterns is None:
        instance_patterns = [
            "n20w20.*.txt",
            "n40w20.*.txt",
        ]

    ensure_dir(output_dir)

    project_root = Path(__file__).resolve().parents[1]
    dumas_dir = project_root / "data" / "Dumas"

    instance_paths: list[Path] = []

    for pattern in instance_patterns:
        instance_paths.extend(sorted(dumas_dir.glob(pattern)))

    if not instance_paths:
        raise FileNotFoundError(
            "Nie znaleziono instancji Dumas dla wzorcow: "
            f"{instance_patterns}. Sprawdz katalog: {dumas_dir}"
        )

    parameter_sets: list[dict[str, float | str]] = []

    for value in alpha_values:
        parameter_sets.append(
            {
                "parameter": "alpha",
                "parameter_value": value,
                "alpha": value,
                "beta": 3.0,
                "rho": 0.4,
            }
        )

    for value in beta_values:
        parameter_sets.append(
            {
                "parameter": "beta",
                "parameter_value": value,
                "alpha": 1.0,
                "beta": value,
                "rho": 0.4,
            }
        )

    for value in rho_values:
        parameter_sets.append(
            {
                "parameter": "rho",
                "parameter_value": value,
                "alpha": 1.0,
                "beta": 3.0,
                "rho": value,
            }
        )

    all_results: list[dict[str, Any]] = []

    for parameter_set in parameter_sets:
        parameter = str(parameter_set["parameter"])
        parameter_value = float(parameter_set["parameter_value"])

        print(f"\nParametr {parameter} = {parameter_value}")

        for instance_index, instance_path in enumerate(instance_paths):
            print(
                f"  Instancja {instance_index + 1}/{len(instance_paths)}: "
                f"{instance_path.name}"
            )

            instance = TSPTWInstance.from_lib_file(
                path=instance_path,
                penalty_lambda=penalty_lambda,
            )

            optimizer = AntColonyOptimizer(
                instance=instance,
                n_ants=n_ants,
                n_iterations=n_iterations,
                alpha=float(parameter_set["alpha"]),
                beta=float(parameter_set["beta"]),
                gamma=2.0,
                rho=float(parameter_set["rho"]),
                q=100.0,
                initial_pheromone=1.0,
                elitist_weight=2.0,
                use_2opt=True,
                local_search_probability=1.0,
                two_opt_max_iterations=two_opt_max_iterations,
                seed=4000 + instance_index,
            )

            start_time = time.perf_counter()
            best_route, best_evaluation, _ = optimizer.run()
            end_time = time.perf_counter()

            all_results.append(
                {
                    "experiment": "aco_parameters",
                    "parameter": parameter,
                    "parameter_value": parameter_value,
                    "instance": instance_path.name,
                    "instance_family": "Dumas",
                    "n_nodes": instance.n_cities,
                    "n_customers": instance.n_cities - 1,
                    "penalty_lambda": penalty_lambda,
                    "n_ants": n_ants,
                    "n_iterations": n_iterations,
                    "alpha": float(parameter_set["alpha"]),
                    "beta": float(parameter_set["beta"]),
                    "gamma": 2.0,
                    "rho": float(parameter_set["rho"]),
                    "two_opt_max_iterations": two_opt_max_iterations,
                    "objective": best_evaluation["objective"],
                    "distance": best_evaluation["distance"],
                    "total_lateness": best_evaluation["total_lateness"],
                    "total_waiting_time": best_evaluation["total_waiting_time"],
                    "finish_time": best_evaluation["finish_time"],
                    "runtime_seconds": end_time - start_time,
                    "best_route": best_route,
                }
            )

    results_df = pd.DataFrame(all_results)

    raw_path = Path(output_dir) / "dumas_parameter_experiment_raw.csv"
    summary_path = Path(output_dir) / "dumas_parameter_experiment_summary.csv"

    results_df.to_csv(raw_path, index=False)

    summary_df = summarize_dumas_parameter_results(results_df)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nZapisano wyniki szczegolowe: {raw_path}")
    print(f"Zapisano podsumowanie:       {summary_path}")

    return results_df


def summarize_dumas_parameter_results(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results_df.groupby(["parameter", "parameter_value", "n_customers"])
        .agg(
            objective_mean=("objective", "mean"),
            objective_min=("objective", "min"),
            objective_std=("objective", "std"),
            distance_mean=("distance", "mean"),
            lateness_mean=("total_lateness", "mean"),
            waiting_mean=("total_waiting_time", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
        .sort_values(["parameter", "n_customers", "parameter_value"])
    )

    return summary


def plot_dumas_parameter_objective(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/params/plots/dumas_parameter_objective.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_parameter_results(results_df)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    parameters = ["alpha", "beta", "rho"]

    for ax, parameter in zip(axes, parameters):
        parameter_rows = summary_df[summary_df["parameter"] == parameter]

        for n_customers in sorted(parameter_rows["n_customers"].unique()):
            rows = parameter_rows[parameter_rows["n_customers"] == n_customers]
            ax.errorbar(
                rows["parameter_value"],
                rows["objective_mean"],
                yerr=rows["objective_std"],
                marker="o",
                linewidth=2,
                capsize=4,
                label=f"{n_customers} klientow",
            )

        ax.set_title(f"Wplyw parametru {parameter}")
        ax.set_xlabel(parameter)
        ax.set_ylabel("Srednia funkcja celu")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_parameter_lateness(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/params/plots/dumas_parameter_lateness.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_parameter_results(results_df)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    parameters = ["alpha", "beta", "rho"]

    for ax, parameter in zip(axes, parameters):
        parameter_rows = summary_df[summary_df["parameter"] == parameter]

        for n_customers in sorted(parameter_rows["n_customers"].unique()):
            rows = parameter_rows[parameter_rows["n_customers"] == n_customers]
            ax.plot(
                rows["parameter_value"],
                rows["lateness_mean"],
                marker="o",
                linewidth=2,
                label=f"{n_customers} klientow",
            )

        ax.set_title(f"Spoznienia a {parameter}")
        ax.set_xlabel(parameter)
        ax.set_ylabel("Srednia suma spoznien")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_parameter_runtime(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/params/plots/dumas_parameter_runtime.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_parameter_results(results_df)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    parameters = ["alpha", "beta", "rho"]

    for ax, parameter in zip(axes, parameters):
        parameter_rows = summary_df[summary_df["parameter"] == parameter]

        for n_customers in sorted(parameter_rows["n_customers"].unique()):
            rows = parameter_rows[parameter_rows["n_customers"] == n_customers]
            ax.plot(
                rows["parameter_value"],
                rows["runtime_mean"],
                marker="o",
                linewidth=2,
                label=f"{n_customers} klientow",
            )

        ax.set_title(f"Czas dzialania a {parameter}")
        ax.set_xlabel(parameter)
        ax.set_ylabel("Sredni czas [s]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_parameter_boxplot(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/params/plots/dumas_parameter_boxplot.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    labels = []
    data = []

    for parameter in ["alpha", "beta", "rho"]:
        parameter_rows = results_df[results_df["parameter"] == parameter]

        for value in sorted(parameter_rows["parameter_value"].unique()):
            labels.append(f"{parameter}={value:g}")
            data.append(
                parameter_rows.loc[
                    parameter_rows["parameter_value"] == value,
                    "objective",
                ]
            )

    plt.figure(figsize=(13, 6))
    plt.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        showmeans=True,
    )
    plt.title("Dumas: rozklad funkcji celu dla parametrow ACO")
    plt.xlabel("Testowana wartosc parametru")
    plt.ylabel("Funkcja celu")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_parameter_charts(results_df: pd.DataFrame) -> None:
    plots_dir = Path("results/params/plots")

    plot_dumas_parameter_objective(
        results_df,
        save_path=plots_dir / "dumas_parameter_objective.png",
    )
    plot_dumas_parameter_lateness(
        results_df,
        save_path=plots_dir / "dumas_parameter_lateness.png",
    )
    plot_dumas_parameter_runtime(
        results_df,
        save_path=plots_dir / "dumas_parameter_runtime.png",
    )
    plot_dumas_parameter_boxplot(
        results_df,
        save_path=plots_dir / "dumas_parameter_boxplot.png",
    )


def run_dumas_penalty_experiment(
    penalty_values: list[float] | None = None,
    instance_patterns: list[str] | None = None,
    n_ants: int = 20,
    n_iterations: int = 50,
    two_opt_max_iterations: int = 15,
    output_dir: str | Path = "results/penalty/tables",
) -> pd.DataFrame:
    """
    Bada wplyw kary za naruszenie okien czasowych na rozwiazania ACO.

    Zmieniany jest parametr penalty_lambda w funkcji celu:
        objective = distance + penalty_lambda * total_lateness
    """

    if penalty_values is None:
        penalty_values = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]

    if instance_patterns is None:
        instance_patterns = [
            "n20w20.*.txt",
            "n40w20.*.txt",
        ]

    ensure_dir(output_dir)

    project_root = Path(__file__).resolve().parents[1]
    dumas_dir = project_root / "data" / "Dumas"

    instance_paths: list[Path] = []

    for pattern in instance_patterns:
        instance_paths.extend(sorted(dumas_dir.glob(pattern)))

    if not instance_paths:
        raise FileNotFoundError(
            "Nie znaleziono instancji Dumas dla wzorcow: "
            f"{instance_patterns}. Sprawdz katalog: {dumas_dir}"
        )

    all_results: list[dict[str, Any]] = []

    for penalty_lambda in penalty_values:
        print(f"\nPenalty lambda = {penalty_lambda}")

        for instance_index, instance_path in enumerate(instance_paths):
            print(
                f"  Instancja {instance_index + 1}/{len(instance_paths)}: "
                f"{instance_path.name}"
            )

            instance = TSPTWInstance.from_lib_file(
                path=instance_path,
                penalty_lambda=penalty_lambda,
            )

            optimizer = AntColonyOptimizer(
                instance=instance,
                n_ants=n_ants,
                n_iterations=n_iterations,
                alpha=1.0,
                beta=3.0,
                gamma=2.0,
                rho=0.4,
                q=100.0,
                initial_pheromone=1.0,
                elitist_weight=2.0,
                use_2opt=True,
                local_search_probability=1.0,
                two_opt_max_iterations=two_opt_max_iterations,
                seed=5000 + instance_index,
            )

            start_time = time.perf_counter()
            best_route, best_evaluation, _ = optimizer.run()
            end_time = time.perf_counter()

            all_results.append(
                {
                    "experiment": "penalty_lambda",
                    "instance": instance_path.name,
                    "instance_family": "Dumas",
                    "n_nodes": instance.n_cities,
                    "n_customers": instance.n_cities - 1,
                    "penalty_lambda": penalty_lambda,
                    "n_ants": n_ants,
                    "n_iterations": n_iterations,
                    "two_opt_max_iterations": two_opt_max_iterations,
                    "objective": best_evaluation["objective"],
                    "distance": best_evaluation["distance"],
                    "total_lateness": best_evaluation["total_lateness"],
                    "total_waiting_time": best_evaluation["total_waiting_time"],
                    "finish_time": best_evaluation["finish_time"],
                    "runtime_seconds": end_time - start_time,
                    "best_route": best_route,
                }
            )

    results_df = pd.DataFrame(all_results)

    raw_path = Path(output_dir) / "dumas_penalty_experiment_raw.csv"
    summary_path = Path(output_dir) / "dumas_penalty_experiment_summary.csv"

    results_df.to_csv(raw_path, index=False)

    summary_df = summarize_dumas_penalty_results(results_df)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nZapisano wyniki szczegolowe: {raw_path}")
    print(f"Zapisano podsumowanie:       {summary_path}")

    return results_df


def summarize_dumas_penalty_results(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results_df.groupby(["n_customers", "penalty_lambda"])
        .agg(
            objective_mean=("objective", "mean"),
            objective_min=("objective", "min"),
            objective_std=("objective", "std"),
            distance_mean=("distance", "mean"),
            distance_std=("distance", "std"),
            lateness_mean=("total_lateness", "mean"),
            lateness_std=("total_lateness", "std"),
            waiting_mean=("total_waiting_time", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
        .sort_values(["n_customers", "penalty_lambda"])
    )

    return summary


def plot_dumas_penalty_objective(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/penalty/plots/dumas_penalty_objective.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_penalty_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.errorbar(
            rows["penalty_lambda"],
            rows["objective_mean"],
            yerr=rows["objective_std"],
            marker="o",
            linewidth=2,
            capsize=4,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: wplyw kary na funkcje celu")
    plt.xlabel("Penalty lambda")
    plt.ylabel("Srednia wartosc funkcji celu")
    plt.xscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_penalty_lateness(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/penalty/plots/dumas_penalty_lateness.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_penalty_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.plot(
            rows["penalty_lambda"],
            rows["lateness_mean"],
            marker="o",
            linewidth=2,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: wplyw kary na srednie spoznienia")
    plt.xlabel("Penalty lambda")
    plt.ylabel("Srednia suma spoznien")
    plt.xscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_penalty_distance(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/penalty/plots/dumas_penalty_distance.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_penalty_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.plot(
            rows["penalty_lambda"],
            rows["distance_mean"],
            marker="o",
            linewidth=2,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: wplyw kary na dlugosc trasy")
    plt.xlabel("Penalty lambda")
    plt.ylabel("Srednia dlugosc trasy")
    plt.xscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_penalty_tradeoff(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/penalty/plots/dumas_penalty_tradeoff.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_penalty_results(results_df)

    plt.figure(figsize=(9, 7))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.plot(
            rows["distance_mean"],
            rows["lateness_mean"],
            marker="o",
            linewidth=2,
            label=f"{n_customers} klientow",
        )

        for _, row in rows.iterrows():
            plt.text(
                row["distance_mean"],
                row["lateness_mean"],
                f"{row['penalty_lambda']:g}",
                fontsize=8,
                ha="left",
                va="bottom",
            )

    plt.title("Dumas: kompromis dlugosc trasy vs spoznienia")
    plt.xlabel("Srednia dlugosc trasy")
    plt.ylabel("Srednia suma spoznien")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Rozmiar")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_penalty_boxplot(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/penalty/plots/dumas_penalty_boxplot.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    penalty_values = sorted(results_df["penalty_lambda"].unique())
    data = [
        results_df.loc[
            results_df["penalty_lambda"] == penalty_lambda,
            "total_lateness",
        ]
        for penalty_lambda in penalty_values
    ]

    plt.figure(figsize=(10, 6))
    plt.boxplot(
        data,
        labels=[f"{value:g}" for value in penalty_values],
        patch_artist=True,
        showmeans=True,
    )
    plt.title("Dumas: rozklad spoznien dla roznych kar")
    plt.xlabel("Penalty lambda")
    plt.ylabel("Suma spoznien")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_penalty_charts(results_df: pd.DataFrame) -> None:
    plots_dir = Path("results/penalty/plots")

    plot_dumas_penalty_objective(
        results_df,
        save_path=plots_dir / "dumas_penalty_objective.png",
    )
    plot_dumas_penalty_lateness(
        results_df,
        save_path=plots_dir / "dumas_penalty_lateness.png",
    )
    plot_dumas_penalty_distance(
        results_df,
        save_path=plots_dir / "dumas_penalty_distance.png",
    )
    plot_dumas_penalty_tradeoff(
        results_df,
        save_path=plots_dir / "dumas_penalty_tradeoff.png",
    )
    plot_dumas_penalty_boxplot(
        results_df,
        save_path=plots_dir / "dumas_penalty_boxplot.png",
    )


def run_dumas_local_search_experiment(
    local_search_probabilities: list[float] | None = None,
    instance_patterns: list[str] | None = None,
    penalty_lambda: float = 10.0,
    n_ants: int = 10,
    n_iterations: int = 25,
    two_opt_max_iterations: int = 10,
    output_dir: str | Path = "results/local_search/tables",
) -> pd.DataFrame:
    """
    Bada wplyw lokalnego przeszukiwania 2-opt na jakosc rozwiazan ACO.

    Lokalnego przeszukiwania nie stosujemy na sztywno dla kazdej mrowki.
    Zmieniamy prawdopodobienstwo uruchomienia 2-opt po zbudowaniu trasy.
    """

    if local_search_probabilities is None:
        local_search_probabilities = [0.0, 0.05, 0.15, 0.30]

    if instance_patterns is None:
        instance_patterns = [
            "n20w20.*.txt",
            "n40w20.*.txt",
        ]

    ensure_dir(output_dir)

    project_root = Path(__file__).resolve().parents[1]
    dumas_dir = project_root / "data" / "Dumas"

    instance_paths: list[Path] = []

    for pattern in instance_patterns:
        instance_paths.extend(sorted(dumas_dir.glob(pattern)))

    if not instance_paths:
        raise FileNotFoundError(
            "Nie znaleziono instancji Dumas dla wzorcow: "
            f"{instance_patterns}. Sprawdz katalog: {dumas_dir}"
        )

    all_results: list[dict[str, Any]] = []

    for local_search_probability in local_search_probabilities:
        use_2opt = local_search_probability > 0.0
        variant_name = (
            "ACO bez 2-opt"
            if not use_2opt
            else f"ACO + 2-opt p={local_search_probability:g}"
        )

        print(f"\nWariant lokalnego przeszukiwania: {variant_name}")

        for instance_index, instance_path in enumerate(instance_paths):
            print(
                f"  Instancja {instance_index + 1}/{len(instance_paths)}: "
                f"{instance_path.name}"
            )

            instance = TSPTWInstance.from_lib_file(
                path=instance_path,
                penalty_lambda=penalty_lambda,
            )

            optimizer = AntColonyOptimizer(
                instance=instance,
                n_ants=n_ants,
                n_iterations=n_iterations,
                alpha=1.0,
                beta=3.0,
                gamma=2.0,
                rho=0.4,
                q=100.0,
                initial_pheromone=1.0,
                elitist_weight=2.0,
                use_2opt=use_2opt,
                local_search_probability=local_search_probability,
                two_opt_max_iterations=two_opt_max_iterations,
                seed=6000 + instance_index,
            )

            start_time = time.perf_counter()
            best_route, best_evaluation, _ = optimizer.run()
            end_time = time.perf_counter()

            all_results.append(
                {
                    "experiment": "local_search",
                    "variant": variant_name,
                    "instance": instance_path.name,
                    "instance_family": "Dumas",
                    "n_nodes": instance.n_cities,
                    "n_customers": instance.n_cities - 1,
                    "penalty_lambda": penalty_lambda,
                    "n_ants": n_ants,
                    "n_iterations": n_iterations,
                    "use_2opt": use_2opt,
                    "local_search_probability": local_search_probability,
                    "two_opt_max_iterations": two_opt_max_iterations,
                    "objective": best_evaluation["objective"],
                    "distance": best_evaluation["distance"],
                    "total_lateness": best_evaluation["total_lateness"],
                    "total_waiting_time": best_evaluation["total_waiting_time"],
                    "finish_time": best_evaluation["finish_time"],
                    "runtime_seconds": end_time - start_time,
                    "best_route": best_route,
                }
            )

    results_df = pd.DataFrame(all_results)

    raw_path = Path(output_dir) / "dumas_local_search_experiment_raw.csv"
    summary_path = Path(output_dir) / "dumas_local_search_experiment_summary.csv"

    results_df.to_csv(raw_path, index=False)

    summary_df = summarize_dumas_local_search_results(results_df)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nZapisano wyniki szczegolowe: {raw_path}")
    print(f"Zapisano podsumowanie:       {summary_path}")

    return results_df


def summarize_dumas_local_search_results(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results_df.groupby(
            [
                "n_customers",
                "variant",
                "use_2opt",
                "local_search_probability",
                "two_opt_max_iterations",
            ]
        )
        .agg(
            objective_mean=("objective", "mean"),
            objective_min=("objective", "min"),
            objective_std=("objective", "std"),
            distance_mean=("distance", "mean"),
            lateness_mean=("total_lateness", "mean"),
            waiting_mean=("total_waiting_time", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
        .sort_values(["n_customers", "local_search_probability"])
    )

    baseline = (
        summary[summary["local_search_probability"] == 0.0][
            ["n_customers", "objective_mean"]
        ]
        .rename(columns={"objective_mean": "aco_without_2opt_objective_mean"})
    )

    summary = summary.merge(baseline, on="n_customers", how="left")
    summary["improvement_vs_aco_without_2opt_percent"] = (
        100.0
        * (
            summary["aco_without_2opt_objective_mean"]
            - summary["objective_mean"]
        )
        / summary["aco_without_2opt_objective_mean"]
    )

    summary = summary.drop(columns=["aco_without_2opt_objective_mean"])

    return summary


def plot_dumas_local_search_objective(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/local_search/plots/dumas_local_search_objective.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_local_search_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.errorbar(
            rows["local_search_probability"],
            rows["objective_mean"],
            yerr=rows["objective_std"],
            marker="o",
            linewidth=2,
            capsize=4,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: wplyw prawdopodobienstwa 2-opt na funkcje celu")
    plt.xlabel("Prawdopodobienstwo uruchomienia 2-opt")
    plt.ylabel("Srednia wartosc funkcji celu")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_local_search_lateness(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/local_search/plots/dumas_local_search_lateness.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_local_search_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.plot(
            rows["local_search_probability"],
            rows["lateness_mean"],
            marker="o",
            linewidth=2,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: wplyw prawdopodobienstwa 2-opt na spoznienia")
    plt.xlabel("Prawdopodobienstwo uruchomienia 2-opt")
    plt.ylabel("Srednia suma spoznien")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_local_search_runtime(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/local_search/plots/dumas_local_search_runtime.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_local_search_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.plot(
            rows["local_search_probability"],
            rows["runtime_mean"],
            marker="o",
            linewidth=2,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: koszt czasowy lokalnego przeszukiwania")
    plt.xlabel("Prawdopodobienstwo uruchomienia 2-opt")
    plt.ylabel("Sredni czas dzialania [s]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_local_search_improvement(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/local_search/plots/dumas_local_search_improvement.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_dumas_local_search_results(results_df)

    plt.figure(figsize=(10, 6))

    for n_customers in sorted(summary_df["n_customers"].unique()):
        rows = summary_df[summary_df["n_customers"] == n_customers]
        plt.plot(
            rows["local_search_probability"],
            rows["improvement_vs_aco_without_2opt_percent"],
            marker="o",
            linewidth=2,
            label=f"{n_customers} klientow",
        )

    plt.title("Dumas: poprawa wzgledem ACO bez 2-opt")
    plt.xlabel("Prawdopodobienstwo uruchomienia 2-opt")
    plt.ylabel("Poprawa funkcji celu [%]")
    plt.axhline(0.0, color="black", linewidth=1, alpha=0.45)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_local_search_boxplot(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/local_search/plots/dumas_local_search_boxplot.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    probability_values = sorted(results_df["local_search_probability"].unique())
    data = [
        results_df.loc[
            results_df["local_search_probability"] == probability,
            "objective",
        ]
        for probability in probability_values
    ]

    plt.figure(figsize=(10, 6))
    plt.boxplot(
        data,
        labels=[f"{value:g}" for value in probability_values],
        patch_artist=True,
        showmeans=True,
    )
    plt.title("Dumas: rozklad funkcji celu dla wariantow 2-opt")
    plt.xlabel("Prawdopodobienstwo uruchomienia 2-opt")
    plt.ylabel("Funkcja celu")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_dumas_local_search_charts(results_df: pd.DataFrame) -> None:
    plots_dir = Path("results/local_search/plots")

    plot_dumas_local_search_objective(
        results_df,
        save_path=plots_dir / "dumas_local_search_objective.png",
    )
    plot_dumas_local_search_lateness(
        results_df,
        save_path=plots_dir / "dumas_local_search_lateness.png",
    )
    plot_dumas_local_search_runtime(
        results_df,
        save_path=plots_dir / "dumas_local_search_runtime.png",
    )
    plot_dumas_local_search_improvement(
        results_df,
        save_path=plots_dir / "dumas_local_search_improvement.png",
    )
    plot_dumas_local_search_boxplot(
        results_df,
        save_path=plots_dir / "dumas_local_search_boxplot.png",
    )


def _ordered_methods(results_df: pd.DataFrame) -> list[str]:
    preferred_order = [
        "Random",
        "Nearest Neighbor",
        "Time-aware Nearest Neighbor",
        "ACO",
        "ACO + 2-opt",
    ]

    present_methods = set(results_df["method"].unique())
    ordered = [method for method in preferred_order if method in present_methods]
    ordered.extend(sorted(present_methods - set(ordered)))

    return ordered


def plot_method_comparison(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/method_comparison_objective.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_results(results_df)

    plt.figure(figsize=(13, 7))

    plt.bar(
        summary_df["method"],
        summary_df["objective_mean"],
        yerr=summary_df["objective_std"],
        capsize=5,
    )

    plt.title("Porównanie metod — średnia wartość funkcji celu")
    plt.xlabel("Metoda")
    plt.ylabel("Średnia wartość funkcji celu")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_lateness_comparison(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/method_comparison_lateness.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_results(results_df)

    plt.figure(figsize=(13, 7))

    plt.bar(
        summary_df["method"],
        summary_df["lateness_mean"],
    )

    plt.title("Porównanie metod — średnia suma spóźnień")
    plt.xlabel("Metoda")
    plt.ylabel("Średnia suma spóźnień")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_runtime_comparison(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/method_comparison_runtime.png",
) -> None:
    ensure_dir(Path(save_path).parent)

    summary_df = summarize_results(results_df)

    plt.figure(figsize=(13, 7))

    plt.bar(
        summary_df["method"],
        summary_df["runtime_mean"],
    )

    plt.title("Porównanie metod — średni czas działania")
    plt.xlabel("Metoda")
    plt.ylabel("Średni czas działania [s]")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")

def main() -> None:
    base_tables_dir = Path("results/base/tables")
    base_plots_dir = Path("results/base/plots")

    results_df = run_dumas_method_comparison(
        output_dir=base_tables_dir,
    )

    summary_df = summarize_dumas_results(results_df)

    print("\nPodsumowanie:")
    print(summary_df.to_string(index=False))

    plot_method_comparison(
        results_df,
        save_path=base_plots_dir / "method_comparison_objective.png",
    )
    plot_lateness_comparison(
        results_df,
        save_path=base_plots_dir / "method_comparison_lateness.png",
    )
    plot_runtime_comparison(
        results_df,
        save_path=base_plots_dir / "method_comparison_runtime.png",
    )
    plot_dumas_extra_charts(results_df)


if __name__ == "__main__":
    main()
