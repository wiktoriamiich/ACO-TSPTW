import random
from typing import List

from src.instance import TSPTWInstance


def random_route(instance: TSPTWInstance, seed: int | None = None) -> List[int]:
    """
    Generuje losową poprawną trasę zawierającą wszystkich klientów.
    Depot 0 nie jest umieszczany w trasie, bo evaluate_route dodaje go automatycznie.
    """

    if seed is not None:
        random.seed(seed)

    route = list(range(1, instance.n_cities))
    random.shuffle(route)
    return route


def nearest_neighbor_distance(instance: TSPTWInstance) -> List[int]:
    """
    Klasyczny algorytm najbliższego sąsiada.

    W każdym kroku wybiera najbliższe nieodwiedzone miasto.
    Ignoruje okna czasowe.
    """

    unvisited = set(range(1, instance.n_cities))
    route = []

    current_city = 0

    while unvisited:
        next_city = min(
            unvisited,
            key=lambda city: instance.distance_matrix[current_city, city],
        )

        route.append(next_city)
        unvisited.remove(next_city)
        current_city = next_city

    return route


def nearest_neighbor_time_aware(
    instance: TSPTWInstance,
    distance_weight: float = 1.0,
    waiting_weight: float = 0.3,
    lateness_weight: float = 5.0,
) -> List[int]:
    """
    Wariant najbliższego sąsiada dostosowany do TSPTW.

    Wybiera miasto o najmniejszym koszcie lokalnym:

        score = distance_weight * distance
              + waiting_weight * waiting_time
              + lateness_weight * lateness

    Dzięki temu algorytm nie patrzy wyłącznie na odległość,
    ale także unika dużych spóźnień.
    """

    unvisited = set(range(1, instance.n_cities))
    route = []

    current_city = 0
    current_time = 0.0

    while unvisited:
        best_city = None
        best_score = float("inf")

        for candidate_city in unvisited:
            city = instance.cities[candidate_city]

            travel_time = instance.distance_matrix[current_city, candidate_city]
            arrival_time = current_time + travel_time

            waiting_time = max(0.0, city.earliest - arrival_time)
            service_start_time = arrival_time + waiting_time
            lateness = max(0.0, service_start_time - city.latest)

            score = (
                distance_weight * travel_time
                + waiting_weight * waiting_time
                + lateness_weight * lateness
            )

            if score < best_score:
                best_score = score
                best_city = candidate_city

        route.append(best_city)
        unvisited.remove(best_city)

        selected_city = instance.cities[best_city]
        travel_time = instance.distance_matrix[current_city, best_city]
        arrival_time = current_time + travel_time
        waiting_time = max(0.0, selected_city.earliest - arrival_time)
        service_start_time = arrival_time + waiting_time

        current_time = service_start_time + selected_city.service_time
        current_city = best_city

    return route