from src.experiments import (
    plot_dumas_local_search_charts,
    run_dumas_local_search_experiment,
    summarize_dumas_local_search_results,
)


def main() -> None:
    results_df = run_dumas_local_search_experiment()
    summary_df = summarize_dumas_local_search_results(results_df)

    print("\nPodsumowanie wplywu lokalnego przeszukiwania:")
    print(summary_df.to_string(index=False))

    plot_dumas_local_search_charts(results_df)


if __name__ == "__main__":
    main()
