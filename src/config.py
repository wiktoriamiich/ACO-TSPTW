"""
Konfiguracja projektu.

W tym pliku znajdują się ustawienia źródła danych,
parametry funkcji celu oraz parametry algorytmu ACO.
"""

# Źródło danych:
# - "csv_10"
# - "csv_20"
# - "benchmark"
DATA_SOURCE = "csv_20"

# Pliki danych
CSV_10_FILENAME = "example_tsptw_10.csv"
CSV_20_FILENAME = "example_tsptw_20.csv"
#BENCHMARK_FILENAME = "dumas.txt"


# Parametr kary za spóźnienie w funkcji celu:
# objective = distance + PENALTY_LAMBDA * total_lateness
PENALTY_LAMBDA = 10.0


# Parametry podstawowego ACO.
ACO_PARAMS = {
    "n_ants": 40,
    "n_iterations": 150,
    "alpha": 1.0,
    "beta": 3.0,
    "gamma": 2.0,
    "rho": 0.4,
    "q": 100.0,
    "initial_pheromone": 1.0,
    "elitist_weight": 2.0,
    "use_2opt": False,
    "local_search_probability": 0.0,
    "waiting_weight": 1.0,
    "lateness_weight": 1.0,
    "seed": 42,
}


# Parametry hybrydowego ACO + 2-opt.
ACO_2OPT_PARAMS = {
    "n_ants": 40,
    "n_iterations": 150,
    "alpha": 1.0,
    "beta": 3.0,
    "gamma": 2.0,
    "rho": 0.4,
    "q": 100.0,
    "initial_pheromone": 1.0,
    "elitist_weight": 2.0,
    "use_2opt": True,
    "local_search_probability": 0.15,
    "two_opt_max_iterations": 30,
    "waiting_weight": 1.0,
    "lateness_weight": 1.0,
    "seed": 42,
}