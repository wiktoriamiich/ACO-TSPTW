from src.experiments import (
    plot_dumas_parameter_charts,
    run_dumas_parameter_experiment,
    summarize_dumas_parameter_results,
)


def main() -> None:
    results_df = run_dumas_parameter_experiment()
    summary_df = summarize_dumas_parameter_results(results_df)

    print("\nPodsumowanie wplywu parametrow ACO:")
    print(summary_df.to_string(index=False))

    plot_dumas_parameter_charts(results_df)


if __name__ == "__main__":
    main()
