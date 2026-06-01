from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import pandas as pd

from src.aco import AntColonyOptimizer
from src.baselines import (
    nearest_neighbor_distance,
    nearest_neighbor_time_aware,
    random_route,
)
from src.instance import TSPTWInstance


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
    results_df = run_method_comparison(
        n_customers=20,
        n_instances=5,
        penalty_lambda=10.0,
        n_ants=25,
        n_iterations=80,
        two_opt_max_iterations=25,
    )

    summary_df = summarize_results(results_df)

    print("\nPodsumowanie:")
    print(summary_df.to_string(index=False))

    plot_method_comparison(results_df)
    plot_lateness_comparison(results_df)
    plot_runtime_comparison(results_df)


if __name__ == "__main__":
    main()