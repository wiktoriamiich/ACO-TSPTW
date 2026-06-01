from src.instance import TSPTWInstance


def two_opt(
    route: list[int],
    instance: TSPTWInstance,
    max_iterations: int = 100,
) -> list[int]:
    """
    Lokalna poprawa trasy metodą 2-opt.

    Klasyczny 2-opt zamienia kolejność fragmentu trasy.
    W tym projekcie akceptujemy zmianę wtedy, gdy poprawia pełną funkcję celu:

        objective = distance + penalty_lambda * total_lateness

    Czyli metoda uwzględnia zarówno długość trasy, jak i spóźnienia.
    """

    best_route = route.copy()
    best_objective = instance.evaluate_route(best_route)["objective"]

    n = len(best_route)
    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1

        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue

                new_route = best_route[:i + 1] + best_route[i + 1:j + 1][::-1] + best_route[j + 1:]
                new_objective = instance.evaluate_route(new_route)["objective"]

                if new_objective < best_objective:
                    best_route = new_route
                    best_objective = new_objective
                    improved = True
                    break

            if improved:
                break

    return best_route