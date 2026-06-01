from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.aco import AntColonyOptimizer
from src.instance import TSPTWInstance


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def run_hybrid_aco(
    instance: TSPTWInstance,
    seed: int,
    n_ants: int,
    n_iterations: int,
    two_opt_max_iterations: int,
) -> tuple[list[int], dict[str, Any], float]:
    """
    Uruchamia pełny wariant hybrydowy:
    ACO + heurystyka czasowa + elitaryzm + 2-opt.
    """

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
        two_opt_max_iterations=two_opt_max_iterations,
        seed=seed,
    )

    start_time = time.perf_counter()
    best_route, best_evaluation, _ = optimizer.run()
    end_time = time.perf_counter()

    runtime = end_time - start_time

    return best_route, best_evaluation, runtime


def run_penalty_experiment(
    penalty_values: list[float],
    n_customers: int = 20,
    n_instances: int = 5,
    n_ants: int = 25,
    n_iterations: int = 80,
    two_opt_max_iterations: int = 25,
    output_dir: str | Path = "results/tables",
) -> pd.DataFrame:
    """
    Bada wpływ współczynnika penalty_lambda na rozwiązania.

    Dla każdego lambda generujemy te same instancje przez te same seedy,
    żeby porównanie było uczciwe. Zmienia się tylko waga kary za spóźnienie.
    """

    ensure_dir(output_dir)

    all_results: list[dict[str, Any]] = []

    for penalty_lambda in penalty_values:
        print(f"\nPenalty lambda = {penalty_lambda}")

        for instance_seed in range(n_instances):
            print(f"  Instancja {instance_seed + 1}/{n_instances}")

            instance = TSPTWInstance.random(
                n_customers=n_customers,
                seed=instance_seed,
                penalty_lambda=penalty_lambda,
            )

            best_route, evaluation, runtime = run_hybrid_aco(
                instance=instance,
                seed=instance_seed,
                n_ants=n_ants,
                n_iterations=n_iterations,
                two_opt_max_iterations=two_opt_max_iterations,
            )

            all_results.append(
                {
                    "penalty_lambda": penalty_lambda,
                    "instance_seed": instance_seed,
                    "n_customers": n_customers,
                    "objective": evaluation["objective"],
                    "distance": evaluation["distance"],
                    "total_lateness": evaluation["total_lateness"],
                    "total_waiting_time": evaluation["total_waiting_time"],
                    "finish_time": evaluation["finish_time"],
                    "runtime_seconds": runtime,
                    "route": best_route,
                }
            )

    results_df = pd.DataFrame(all_results)

    raw_path = Path(output_dir) / "penalty_experiment_raw.csv"
    summary_path = Path(output_dir) / "penalty_experiment_summary.csv"

    results_df.to_csv(raw_path, index=False)

    summary_df = summarize_penalty_results(results_df)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nZapisano wyniki szczegółowe: {raw_path}")
    print(f"Zapisano podsumowanie:       {summary_path}")

    return results_df


def summarize_penalty_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Tworzy tabelę podsumowującą wpływ penalty_lambda.
    """

    summary = (
        results_df.groupby("penalty_lambda")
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
        .sort_values("penalty_lambda")
    )

    return summary


def plot_penalty_vs_lateness(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/penalty_vs_lateness.png",
) -> None:
    """
    Rysuje zależność między penalty_lambda a średnią sumą spóźnień.
    """

    ensure_dir(Path(save_path).parent)

    summary_df = summarize_penalty_results(results_df)

    plt.figure(figsize=(9, 6))

    plt.plot(
        summary_df["penalty_lambda"],
        summary_df["lateness_mean"],
        marker="o",
        linewidth=2,
    )

    plt.title("Wpływ współczynnika kary na średnią sumę spóźnień")
    plt.xlabel("Współczynnik kary za spóźnienie λ")
    plt.ylabel("Średnia suma spóźnień")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_penalty_vs_distance(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/penalty_vs_distance.png",
) -> None:
    """
    Rysuje zależność między penalty_lambda a średnią długością trasy.
    """

    ensure_dir(Path(save_path).parent)

    summary_df = summarize_penalty_results(results_df)

    plt.figure(figsize=(9, 6))

    plt.plot(
        summary_df["penalty_lambda"],
        summary_df["distance_mean"],
        marker="o",
        linewidth=2,
    )

    plt.title("Wpływ współczynnika kary na średnią długość trasy")
    plt.xlabel("Współczynnik kary za spóźnienie λ")
    plt.ylabel("Średnia długość trasy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def plot_penalty_tradeoff(
    results_df: pd.DataFrame,
    save_path: str | Path = "results/plots/penalty_tradeoff_distance_lateness.png",
) -> None:
    """
    Rysuje kompromis między długością trasy a sumą spóźnień.

    Każdy punkt odpowiada jednej wartości penalty_lambda.
    """

    ensure_dir(Path(save_path).parent)

    summary_df = summarize_penalty_results(results_df)

    plt.figure(figsize=(9, 6))

    plt.scatter(
        summary_df["distance_mean"],
        summary_df["lateness_mean"],
        s=80,
    )

    for _, row in summary_df.iterrows():
        plt.text(
            row["distance_mean"],
            row["lateness_mean"],
            f"λ={row['penalty_lambda']}",
            fontsize=9,
        )

    plt.title("Kompromis między długością trasy a spóźnieniami")
    plt.xlabel("Średnia długość trasy")
    plt.ylabel("Średnia suma spóźnień")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres: {save_path}")


def main() -> None:
    penalty_values = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]

    results_df = run_penalty_experiment(
        penalty_values=penalty_values,
        n_customers=20,
        n_instances=5,
        n_ants=25,
        n_iterations=80,
        two_opt_max_iterations=25,
    )

    summary_df = summarize_penalty_results(results_df)

    print("\nPodsumowanie wpływu penalty_lambda:")
    print(summary_df.to_string(index=False))

    plot_penalty_vs_lateness(results_df)
    plot_penalty_vs_distance(results_df)
    plot_penalty_tradeoff(results_df)


if __name__ == "__main__":
    main()