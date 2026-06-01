import pytest

from src.aco import AntColonyOptimizer
from src.baselines import (
    nearest_neighbor_distance,
    nearest_neighbor_time_aware,
    random_route,
)
from src.instance import TSPTWInstance
from src.local_search import two_opt
from src.models import City


def create_small_instance() -> TSPTWInstance:
    cities = [
        City(id=0, x=0.0, y=0.0, earliest=0.0, latest=999.0, service_time=0.0),
        City(id=1, x=0.0, y=10.0, earliest=0.0, latest=999.0, service_time=0.0),
        City(id=2, x=10.0, y=10.0, earliest=0.0, latest=999.0, service_time=0.0),
        City(id=3, x=10.0, y=0.0, earliest=0.0, latest=999.0, service_time=0.0),
        City(id=4, x=5.0, y=5.0, earliest=0.0, latest=999.0, service_time=0.0),
    ]

    return TSPTWInstance(
        cities=cities,
        penalty_lambda=10.0,
    )


def test_evaluate_route_returns_valid_values() -> None:
    instance = create_small_instance()

    route = [1, 2, 3, 4]
    evaluation = instance.evaluate_route(route)

    assert evaluation["distance"] > 0
    assert evaluation["objective"] > 0
    assert evaluation["total_lateness"] == 0
    assert evaluation["total_waiting_time"] == 0
    assert evaluation["finish_time"] > 0


def test_invalid_route_raises_error() -> None:
    instance = create_small_instance()

    invalid_route = [1, 2, 2, 4]

    with pytest.raises(ValueError):
        instance.evaluate_route(invalid_route)


def test_baselines_return_valid_routes() -> None:
    instance = create_small_instance()

    expected = set(range(1, instance.n_cities))

    routes = [
        random_route(instance, seed=123),
        nearest_neighbor_distance(instance),
        nearest_neighbor_time_aware(instance),
    ]

    for route in routes:
        assert set(route) == expected
        assert len(route) == len(expected)


def test_two_opt_does_not_make_solution_worse() -> None:
    instance = create_small_instance()

    route = [1, 3, 2, 4]

    before = instance.evaluate_route(route)["objective"]

    improved_route = two_opt(
        route=route,
        instance=instance,
        max_iterations=50,
    )

    after = instance.evaluate_route(improved_route)["objective"]

    assert set(improved_route) == set(route)
    assert len(improved_route) == len(route)
    assert after <= before


def test_aco_returns_valid_route() -> None:
    instance = create_small_instance()

    aco = AntColonyOptimizer(
        instance=instance,
        n_ants=5,
        n_iterations=5,
        alpha=1.0,
        beta=2.0,
        gamma=1.0,
        rho=0.4,
        q=100.0,
        use_2opt=False,
        seed=42,
    )

    best_route, best_evaluation, history = aco.run()

    expected = set(range(1, instance.n_cities))

    assert set(best_route) == expected
    assert len(best_route) == len(expected)
    assert best_evaluation["objective"] > 0
    assert len(history["global_best_objective"]) == 5


def test_lib_text_loader_reads_benchmark_format() -> None:
    benchmark_text = """
    3
    0 10 20
    10 0 15
    20 15 0
    0 100
    0 100
    0 100
    """

    instance = TSPTWInstance.from_lib_text(
        text=benchmark_text,
        penalty_lambda=10.0,
    )

    assert instance.n_cities == 3
    assert instance.distance_matrix[0, 1] == 10
    assert instance.distance_matrix[1, 2] == 15
    assert instance.cities[0].earliest == 0
    assert instance.cities[0].latest == 100

    route = [1, 2]
    evaluation = instance.evaluate_route(route)

    assert evaluation["distance"] == 45
    assert evaluation["total_lateness"] == 0