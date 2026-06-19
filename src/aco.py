from __future__ import annotations

from typing import Any

import numpy as np

from src.instance import TSPTWInstance
from src.local_search import two_opt


class AntColonyOptimizer:
    """
    Algorytm mrówkowy dla problemu TSPTW z miękkimi oknami czasowymi.

    Trasa ma postać:
        [1, 5, 3, 2, ...]

    Depot 0 nie jest jawnie zapisywany w trasie, ale jest używany jako punkt startu
    i końca podczas oceny rozwiązania.

    Wariant uwzględnia:
    - klasyczny feromon,
    - heurystykę odległościową,
    - heurystykę czasową,
    - kierunkowe odkładanie feromonu,
    - opcjonalne, probabilistyczne 2-opt.
    """

    def __init__(
        self,
        instance: TSPTWInstance,
        n_ants: int = 30,
        n_iterations: int = 100,
        alpha: float = 1.0,
        beta: float = 3.0,
        gamma: float = 2.0,
        rho: float = 0.4,
        q: float = 100.0,
        initial_pheromone: float = 1.0,
        elitist_weight: float = 2.0,
        use_2opt: bool = False,
        local_search_probability: float = 0.0,
        two_opt_max_iterations: int = 50,
        waiting_weight: float = 1.0,
        lateness_weight: float = 1.0,
        min_pheromone: float = 1e-6,
        max_pheromone: float = 1e6,
        seed: int | None = None,
    ) -> None:
        self.instance = instance

        self.n_ants = n_ants
        self.n_iterations = n_iterations

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.rho = rho
        self.q = q
        self.initial_pheromone = initial_pheromone
        self.elitist_weight = elitist_weight

        self.use_2opt = use_2opt
        self.local_search_probability = local_search_probability
        self.two_opt_max_iterations = two_opt_max_iterations

        self.waiting_weight = waiting_weight
        self.lateness_weight = lateness_weight

        self.min_pheromone = min_pheromone
        self.max_pheromone = max_pheromone

        self.rng = np.random.default_rng(seed)

        self.pheromone_matrix: np.ndarray

        self.best_route: list[int] | None = None
        self.best_evaluation: dict[str, Any] | None = None

        self.history: dict[str, list[float]] = {
            "iteration_best_objective": [],
            "global_best_objective": [],
            "mean_objective": [],
            "iteration_best_lateness": [],
            "global_best_lateness": [],
        }

    def run(self) -> tuple[list[int], dict[str, Any], dict[str, list[float]]]:
        """
        Uruchamia algorytm ACO.

        Zwraca:
            best_route,
            best_evaluation,
            history
        """

        self._reset_state()

        for _ in range(self.n_iterations):
            iteration_routes = []
            iteration_evaluations = []

            for _ant_id in range(self.n_ants):
                route = self._construct_route()

                if self._should_apply_local_search():
                    route = two_opt(
                        route=route,
                        instance=self.instance,
                        max_iterations=self.two_opt_max_iterations,
                    )

                evaluation = self.instance.evaluate_route(route)

                iteration_routes.append(route)
                iteration_evaluations.append(evaluation)

                self._update_global_best(route, evaluation)

            self._update_pheromones(iteration_routes, iteration_evaluations)

            iteration_best = min(
                iteration_evaluations,
                key=lambda evaluation: evaluation["objective"],
            )

            mean_objective = float(
                np.mean(
                    [
                        evaluation["objective"]
                        for evaluation in iteration_evaluations
                    ]
                )
            )

            self.history["iteration_best_objective"].append(
                iteration_best["objective"]
            )
            self.history["global_best_objective"].append(
                self.best_evaluation["objective"]
            )
            self.history["mean_objective"].append(mean_objective)
            self.history["iteration_best_lateness"].append(
                iteration_best["total_lateness"]
            )
            self.history["global_best_lateness"].append(
                self.best_evaluation["total_lateness"]
            )

        return self.best_route, self.best_evaluation, self.history

    def _should_apply_local_search(self) -> bool:
        """
        Decyduje, czy dla danej mrówki zastosować lokalne przeszukiwanie.

        2-opt nie jest stosowany na sztywno dla każdej mrówki.
        Dzięki temu algorytm zachowuje charakter mrówkowy, a 2-opt jest tylko
        opcjonalnym mechanizmem wspomagającym.
        """

        if not self.use_2opt:
            return False

        if self.local_search_probability <= 0.0:
            return False

        if self.local_search_probability >= 1.0:
            return True

        return self.rng.random() < self.local_search_probability

    def _reset_state(self) -> None:
        n = self.instance.n_cities

        self.pheromone_matrix = np.full(
            shape=(n, n),
            fill_value=self.initial_pheromone,
            dtype=float,
        )

        np.fill_diagonal(self.pheromone_matrix, 0.0)

        self.best_route = None
        self.best_evaluation = None

        for key in self.history:
            self.history[key] = []

    def _construct_route(self) -> list[int]:
        unvisited = set(range(1, self.instance.n_cities))
        route = []

        current_city = 0
        current_time = 0.0

        while unvisited:
            candidates = list(unvisited)

            probabilities = self._calculate_transition_probabilities(
                current_city=current_city,
                current_time=current_time,
                candidates=candidates,
            )

            next_city = self.rng.choice(candidates, p=probabilities)
            next_city = int(next_city)

            route.append(next_city)
            unvisited.remove(next_city)

            current_time = self._calculate_next_time(
                current_city=current_city,
                next_city=next_city,
                current_time=current_time,
            )

            current_city = next_city

        return route

    def _calculate_transition_probabilities(
        self,
        current_city: int,
        current_time: float,
        candidates: list[int],
    ) -> np.ndarray:
        """
        Oblicza prawdopodobieństwa wyboru kolejnego miasta.

        Prawdopodobieństwo zależy od:
        - feromonu,
        - odwrotności odległości,
        - atrakcyjności czasowej.
        """

        desirabilities = []

        for candidate in candidates:
            pheromone = self.pheromone_matrix[current_city, candidate]
            distance = self.instance.distance_matrix[current_city, candidate]

            eta = 1.0 / (distance + 1e-10)

            theta = self._time_attractiveness(
                current_city=current_city,
                candidate_city=candidate,
                current_time=current_time,
            )

            desirability = (
                (pheromone ** self.alpha)
                * (eta ** self.beta)
                * (theta ** self.gamma)
            )

            desirabilities.append(desirability)

        desirabilities_array = np.array(desirabilities, dtype=float)
        total = desirabilities_array.sum()

        if total <= 0 or not np.isfinite(total):
            return np.full(len(candidates), 1.0 / len(candidates))

        return desirabilities_array / total

    def _time_attractiveness(
        self,
        current_city: int,
        candidate_city: int,
        current_time: float,
    ) -> float:
        """
        Oblicza atrakcyjność czasową kandydata.

        Im większe oczekiwanie lub spóźnienie, tym mniejsza atrakcyjność.
        """

        waiting_time, lateness, _service_start_time = self._calculate_time_effects(
            current_city=current_city,
            next_city=candidate_city,
            current_time=current_time,
        )

        time_penalty = (
            self.waiting_weight * waiting_time
            + self.instance.penalty_lambda * self.lateness_weight * lateness
        )

        return 1.0 / (1.0 + time_penalty)

    def _calculate_time_effects(
        self,
        current_city: int,
        next_city: int,
        current_time: float,
    ) -> tuple[float, float, float]:
        """
        Liczy efekty czasowe przejścia current_city -> next_city.

        Zwraca:
            waiting_time,
            lateness,
            service_start_time
        """

        city = self.instance.cities[next_city]

        travel_time = self.instance.distance_matrix[current_city, next_city]
        arrival_time = current_time + travel_time

        waiting_time = max(0.0, city.earliest - arrival_time)
        service_start_time = arrival_time + waiting_time
        lateness = max(0.0, service_start_time - city.latest)

        return waiting_time, lateness, service_start_time

    def _calculate_next_time(
        self,
        current_city: int,
        next_city: int,
        current_time: float,
    ) -> float:
        city = self.instance.cities[next_city]

        _waiting_time, _lateness, service_start_time = self._calculate_time_effects(
            current_city=current_city,
            next_city=next_city,
            current_time=current_time,
        )

        return service_start_time + city.service_time

    def _update_global_best(
        self,
        route: list[int],
        evaluation: dict[str, Any],
    ) -> None:
        if self.best_evaluation is None:
            self.best_route = route.copy()
            self.best_evaluation = evaluation
            return

        if evaluation["objective"] < self.best_evaluation["objective"]:
            self.best_route = route.copy()
            self.best_evaluation = evaluation

    def _update_pheromones(
        self,
        routes: list[list[int]],
        evaluations: list[dict[str, Any]],
    ) -> None:
        """
        Aktualizuje feromony.

        Feromon jest odkładany kierunkowo i zależy od:
        - jakości całej trasy,
        - lokalnej jakości czasowej danej krawędzi.
        """

        self._evaporate_pheromones()

        for route, evaluation in zip(routes, evaluations):
            self._deposit_pheromone(
                route=route,
                objective=evaluation["objective"],
                multiplier=1.0,
            )

        if self.elitist_weight > 0 and self.best_route is not None:
            self._deposit_pheromone(
                route=self.best_route,
                objective=self.best_evaluation["objective"],
                multiplier=self.elitist_weight,
            )

        np.clip(
            self.pheromone_matrix,
            self.min_pheromone,
            self.max_pheromone,
            out=self.pheromone_matrix,
        )

        np.fill_diagonal(self.pheromone_matrix, 0.0)

    def _evaporate_pheromones(self) -> None:
        self.pheromone_matrix *= 1.0 - self.rho

    def _deposit_pheromone(
        self,
        route: list[int],
        objective: float,
        multiplier: float = 1.0,
    ) -> None:
        """
        Odkłada feromon na krawędziach trasy.

        Depozyt feromonu nie jest jednakowy dla każdej krawędzi.
        Składa się z:
        - jakości całej trasy,
        - jakości czasowej konkretnego przejścia.

        Dzięki temu krawędzie prowadzące do dużych spóźnień dostają mniej feromonu.
        """

        global_quality = multiplier * self.q / (objective + 1e-10)

        full_route = [0] + route + [0]

        current_time = 0.0

        for i in range(len(full_route) - 1):
            city_a = full_route[i]
            city_b = full_route[i + 1]

            if city_b == 0:
                local_time_quality = 1.0
                travel_time = self.instance.distance_matrix[city_a, city_b]
                current_time += travel_time
            else:
                waiting_time, lateness, service_start_time = self._calculate_time_effects(
                    current_city=city_a,
                    next_city=city_b,
                    current_time=current_time,
                )

                local_time_penalty = (
                    self.waiting_weight * waiting_time
                    + self.instance.penalty_lambda
                    * self.lateness_weight
                    * lateness
                )

                local_time_quality = 1.0 / (1.0 + local_time_penalty)

                city = self.instance.cities[city_b]
                current_time = service_start_time + city.service_time

            deposit = global_quality * local_time_quality

            self.pheromone_matrix[city_a, city_b] += deposit