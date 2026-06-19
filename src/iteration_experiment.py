from src.experiments import (
    plot_dumas_iteration_charts,
    run_dumas_iteration_experiment,
    summarize_dumas_iteration_results,
)


def main() -> None:
    results_df = run_dumas_iteration_experiment()
    summary_df = summarize_dumas_iteration_results(results_df)

    print("\nPodsumowanie wplywu liczby iteracji:")
    print(summary_df.to_string(index=False))

    plot_dumas_iteration_charts(results_df)


if __name__ == "__main__":
    main()
