from src.experiments import (
    plot_dumas_penalty_charts,
    run_dumas_penalty_experiment,
    summarize_dumas_penalty_results,
)


def main() -> None:
    results_df = run_dumas_penalty_experiment()
    summary_df = summarize_dumas_penalty_results(results_df)

    print("\nPodsumowanie wplywu kary za naruszenie okien czasowych:")
    print(summary_df.to_string(index=False))

    plot_dumas_penalty_charts(results_df)


if __name__ == "__main__":
    main()
