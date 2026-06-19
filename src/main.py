from pathlib import Path
from datetime import datetime

from src.aco import AntColonyOptimizer
from src.baselines import (
    nearest_neighbor_distance,
    nearest_neighbor_time_aware,
    random_route,
)
from src.config import (
    ACO_2OPT_PARAMS,
    ACO_PARAMS,
    #BENCHMARK_FILENAME,
    CSV_10_FILENAME,
    CSV_20_FILENAME,
    DATA_SOURCE,
    PENALTY_LAMBDA,
)
from src.instance import TSPTWInstance
from src.results import create_result_row, save_results_summary
from src.run_info import save_run_config
from src.visualization import (
    plot_convergence,
    plot_lateness_convergence,
    plot_pheromone_map,
    plot_route,
)


def load_instance(project_root: Path) -> TSPTWInstance:
    """
    Wczytuje instancję problemu na podstawie ustawienia DATA_SOURCE.

    Dostępne źródła:
    - csv_10
    - csv_20
    - benchmark
    """

    if DATA_SOURCE == "csv_10":
        return TSPTWInstance.from_csv(
            path=project_root / "data" / CSV_10_FILENAME,
            penalty_lambda=PENALTY_LAMBDA,
        )

    if DATA_SOURCE == "csv_20":
        return TSPTWInstance.from_csv(
            path=project_root / "data" / CSV_20_FILENAME,
            penalty_lambda=PENALTY_LAMBDA,
        )

    if DATA_SOURCE == "benchmark":
        return TSPTWInstance.from_lib_file(
            path=project_root / "data" / "benchmarks" / BENCHMARK_FILENAME,
            penalty_lambda=PENALTY_LAMBDA,
        )

    raise ValueError(
        "Nieznane DATA_SOURCE. "
        "Dozwolone wartości: 'csv_10', 'csv_20', 'benchmark'."
    )


def print_evaluation(name: str, route: list[int], instance: TSPTWInstance) -> None:
    evaluation = instance.evaluate_route(route)

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Trasa:               {route}")
    print(f"Długość trasy:       {evaluation['distance']:.2f}")
    print(f"Suma oczekiwania:    {evaluation['total_waiting_time']:.2f}")
    print(f"Suma spóźnień:       {evaluation['total_lateness']:.2f}")
    print(f"Funkcja celu:        {evaluation['objective']:.2f}")
    print(f"Czas zakończenia:    {evaluation['finish_time']:.2f}")


def print_aco_result(
        name: str,
        route: list[int],
        evaluation: dict,
) -> None:
    print(f"\n{name}")
    print("-" * len(name))
    print(f"Trasa:               {route}")
    print(f"Długość trasy:       {evaluation['distance']:.2f}")
    print(f"Suma oczekiwania:    {evaluation['total_waiting_time']:.2f}")
    print(f"Suma spóźnień:       {evaluation['total_lateness']:.2f}")
    print(f"Funkcja celu:        {evaluation['objective']:.2f}")
    print(f"Czas zakończenia:    {evaluation['finish_time']:.2f}")


def save_summary_table(
    project_root: Path,
    instance: TSPTWInstance,
    route_random: list[int],
    route_nn_distance: list[int],
    route_nn_time: list[int],
    best_route: list[int],
    best_evaluation: dict,
    best_route_2opt: list[int],
    best_evaluation_2opt: dict,
) -> None:
    """
    Zapisuje tabelę z wynikami metod do pliku CSV.
    """

    tables_dir = project_root / "results" / "tables"

    metadata = {
        "data_source": DATA_SOURCE,
        "n_nodes": instance.n_cities,
        "n_customers": instance.n_cities - 1,
        "penalty_lambda": PENALTY_LAMBDA,
    }

    summary_rows = [
        create_result_row(
            method_name="Random",
            route=route_random,
            evaluation=instance.evaluate_route(route_random),
            metadata=metadata,
        ),
        create_result_row(
            method_name="Nearest Neighbor — distance",
            route=route_nn_distance,
            evaluation=instance.evaluate_route(route_nn_distance),
            metadata=metadata,
        ),
        create_result_row(
            method_name="Nearest Neighbor — time-aware",
            route=route_nn_time,
            evaluation=instance.evaluate_route(route_nn_time),
            metadata=metadata,
        ),
        create_result_row(
            method_name="ACO",
            route=best_route,
            evaluation=best_evaluation,
            metadata=metadata,
        ),
        create_result_row(
            method_name="ACO + 2-opt",
            route=best_route_2opt,
            evaluation=best_evaluation_2opt,
            metadata=metadata,
        ),
    ]

    summary_path = tables_dir / f"{DATA_SOURCE}_summary.csv"

    save_results_summary(
        rows=summary_rows,
        save_path=summary_path,
    )

    print("\nZapisano tabelę wyników:")
    print(summary_path)

    config_path = tables_dir / "run_config.json"

    save_run_config(
        save_path=config_path,
        data_source=DATA_SOURCE,
        penalty_lambda=PENALTY_LAMBDA,
        n_nodes=instance.n_cities,
        n_customers=instance.n_cities - 1,
        aco_params=ACO_PARAMS,
        aco_2opt_params=ACO_2OPT_PARAMS,
        csv_10_filename=CSV_10_FILENAME,
        csv_20_filename=CSV_20_FILENAME,
        benchmark_filename=BENCHMARK_FILENAME,
    )

    print("\nZapisano konfigurację uruchomienia:")
    print(config_path)


def save_plots(
        project_root: Path,
        instance: TSPTWInstance,
        route_nn_distance: list[int],
        best_route: list[int],
        best_route_2opt: list[int],
        history_2opt: dict,
        aco_2opt: AntColonyOptimizer,
) -> None:
    """
    Zapisuje wykresy do katalogu results/plots.
    """

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    plots_dir = project_root / "results" / "plots" / f"{DATA_SOURCE}_{run_id}"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("\nRozpoczynam zapisywanie wykresów do:")
    print(plots_dir)

    plot_route(
        instance=instance,
        route=route_nn_distance,
        title="Trasa wyznaczona metodą Nearest Neighbor",
        save_path=plots_dir / f"{DATA_SOURCE}_route_nearest_neighbor.png",
        show=False,
    )

    plot_route(
        instance=instance,
        route=best_route,
        title="Najlepsza trasa ACO",
        save_path=plots_dir / f"{DATA_SOURCE}_route_aco.png",
        show=False,
    )

    plot_route(
        instance=instance,
        route=best_route_2opt,
        title="Najlepsza trasa ACO + 2-opt",
        save_path=plots_dir / f"{DATA_SOURCE}_route_aco_2opt.png",
        show=False,
    )

    plot_convergence(
        history=history_2opt,
        title="Zbieżność algorytmu ACO + 2-opt",
        save_path=plots_dir / f"{DATA_SOURCE}_convergence_aco_2opt.png",
        show=False,
    )

    plot_lateness_convergence(
        history=history_2opt,
        title="Zmiana sumy spóźnień dla ACO + 2-opt",
        save_path=plots_dir / f"{DATA_SOURCE}_lateness_aco_2opt.png",
        show=False,
    )

    plot_pheromone_map(
        instance=instance,
        pheromone_matrix=aco_2opt.pheromone_matrix,
        title="Mapa feromonów po zakończeniu ACO + 2-opt",
        save_path=plots_dir / f"{DATA_SOURCE}_pheromone_map_aco_2opt.png",
        show=False,
    )

    print("\nZapisano wykresy w katalogu:")
    print(plots_dir)

    print("\nPliki znalezione w katalogu wykresów:")
    saved_files = sorted(plots_dir.glob("*"))

    if not saved_files:
        print("Brak plików w katalogu plots. Sprawdź src/visualization.py.")
    else:
        for file_path in saved_files:
            print(f"- {file_path.name}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    instance = load_instance(project_root)

    print(f"Wczytano instancję: {DATA_SOURCE}")
    print(f"Liczba węzłów razem z depotem: {instance.n_cities}")
    print(f"Liczba klientów: {instance.n_cities - 1}")
    print(f"Współczynnik kary za spóźnienie: {PENALTY_LAMBDA}")

    route_random = random_route(instance, seed=123)
    route_nn_distance = nearest_neighbor_distance(instance)
    route_nn_time = nearest_neighbor_time_aware(instance)

    print_evaluation("Losowa trasa", route_random, instance)
    print_evaluation("Nearest Neighbor — odległość", route_nn_distance, instance)
    print_evaluation("Nearest Neighbor — wariant czasowy", route_nn_time, instance)

    aco = AntColonyOptimizer(
        instance=instance,
        **ACO_PARAMS,
    )

    best_route, best_evaluation, history = aco.run()

    print_aco_result(
        "ACO — wariant z heurystyką czasową",
        best_route,
        best_evaluation,
    )

    aco_2opt = AntColonyOptimizer(
        instance=instance,
        **ACO_2OPT_PARAMS,
    )

    best_route_2opt, best_evaluation_2opt, history_2opt = aco_2opt.run()

    print_aco_result(
        "ACO + 2-opt — wariant hybrydowy",
        best_route_2opt,
        best_evaluation_2opt,
    )

    save_summary_table(
        project_root=project_root,
        instance=instance,
        route_random=route_random,
        route_nn_distance=route_nn_distance,
        route_nn_time=route_nn_time,
        best_route=best_route,
        best_evaluation=best_evaluation,
        best_route_2opt=best_route_2opt,
        best_evaluation_2opt=best_evaluation_2opt,
    )

    save_plots(
        project_root=project_root,
        instance=instance,
        route_nn_distance=route_nn_distance,
        best_route=best_route,
        best_route_2opt=best_route_2opt,
        history_2opt=history_2opt,
        aco_2opt=aco_2opt,
    )


if __name__ == "__main__":
    main()
()