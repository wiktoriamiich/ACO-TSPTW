import math
import random
import re
import urllib.request
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from src.models import City


class TSPTWInstance:
    """
    Instancja problemu komiwojażera z miękkimi oknami czasowymi.

    Obsługiwane formaty danych:
    - CSV:
        id,x,y,earliest,latest,service_time

    - format benchmarkowy López-Ibáñez/Blum:
        liczba węzłów,
        macierz odległości/czasów n x n,
        okna czasowe earliest/latest dla każdego węzła.

    Zakładamy:
    - miasto o id=0 jest depotem,
    - trasa przekazywana do evaluate_route zawiera tylko klientów,
      czyli miasta 1, 2, ..., n-1,
    - komiwojażer startuje z depotu i wraca do depotu.
    """

    def __init__(
        self,
        cities: List[City],
        penalty_lambda: float = 10.0,
        distance_matrix: np.ndarray | None = None,
    ):
        if not cities:
            raise ValueError("Lista miast nie może być pusta.")

        self.cities = cities
        self.n_cities = len(cities)
        self.penalty_lambda = penalty_lambda

        self._validate_city_ids()
        self._validate_time_windows()

        if distance_matrix is None:
            self.distance_matrix = self._compute_distance_matrix()
        else:
            self.distance_matrix = self._validate_external_distance_matrix(
                distance_matrix
            )

    def _validate_city_ids(self) -> None:
        expected_ids = list(range(len(self.cities)))
        actual_ids = [city.id for city in self.cities]

        if actual_ids != expected_ids:
            raise ValueError(
                "Id miast muszą odpowiadać indeksom w liście, np. 0, 1, 2, ..."
            )

    def _validate_time_windows(self) -> None:
        for city in self.cities:
            if city.earliest > city.latest:
                raise ValueError(
                    f"Niepoprawne okno czasowe dla miasta {city.id}: "
                    f"earliest={city.earliest}, latest={city.latest}."
                )

            if city.service_time < 0:
                raise ValueError(
                    f"Czas obsługi miasta {city.id} nie może być ujemny."
                )

    def _validate_external_distance_matrix(
        self,
        distance_matrix: np.ndarray,
    ) -> np.ndarray:
        matrix = np.asarray(distance_matrix, dtype=float).copy()

        expected_shape = (self.n_cities, self.n_cities)

        if matrix.shape != expected_shape:
            raise ValueError(
                f"Macierz odległości ma zły rozmiar. "
                f"Oczekiwano {expected_shape}, otrzymano {matrix.shape}."
            )

        if np.any(matrix < 0):
            raise ValueError("Macierz odległości nie może zawierać wartości ujemnych.")

        np.fill_diagonal(matrix, 0.0)

        return matrix

    def _compute_distance_matrix(self) -> np.ndarray:
        matrix = np.zeros((self.n_cities, self.n_cities), dtype=float)

        for i in range(self.n_cities):
            for j in range(self.n_cities):
                if i != j:
                    matrix[i, j] = self.euclidean_distance(
                        self.cities[i], self.cities[j]
                    )

        return matrix

    @staticmethod
    def euclidean_distance(city_a: City, city_b: City) -> float:
        return math.sqrt((city_a.x - city_b.x) ** 2 + (city_a.y - city_b.y) ** 2)

    def route_distance(self, route: List[int]) -> float:
        """
        Liczy samą długość trasy:
        depot -> klienci -> depot.
        """

        if not route:
            return 0.0

        total_distance = 0.0
        current_city = 0

        for next_city in route:
            total_distance += self.distance_matrix[current_city, next_city]
            current_city = next_city

        total_distance += self.distance_matrix[current_city, 0]

        return total_distance

    def evaluate_route(self, route: List[int]) -> Dict[str, Any]:
        """
        Liczy pełną ocenę trasy dla problemu TSPTW.

        Funkcja celu:

            objective = distance + penalty_lambda * total_lateness

        Za wcześniejszy przyjazd nie ma kary, ale komiwojażer musi poczekać.
        Za spóźnienie naliczana jest kara.

        Dla benchmarków López-Ibáñez/Blum service_time ustawiamy na 0,
        ponieważ czas obsługi może być już uwzględniony w macierzy kosztów.
        """

        self._validate_route(route)

        current_city = 0
        current_time = 0.0

        total_distance = 0.0
        total_waiting_time = 0.0
        total_lateness = 0.0

        arrival_times = {}
        service_start_times = {}

        for next_city in route:
            city = self.cities[next_city]

            travel_time = self.distance_matrix[current_city, next_city]
            arrival_time = current_time + travel_time

            waiting_time = max(0.0, city.earliest - arrival_time)
            service_start_time = arrival_time + waiting_time
            lateness = max(0.0, service_start_time - city.latest)

            total_distance += travel_time
            total_waiting_time += waiting_time
            total_lateness += lateness

            arrival_times[next_city] = arrival_time
            service_start_times[next_city] = service_start_time

            current_time = service_start_time + city.service_time
            current_city = next_city

        return_distance = self.distance_matrix[current_city, 0]
        total_distance += return_distance
        current_time += return_distance

        objective = total_distance + self.penalty_lambda * total_lateness

        return {
            "route": route,
            "distance": total_distance,
            "total_waiting_time": total_waiting_time,
            "total_lateness": total_lateness,
            "objective": objective,
            "finish_time": current_time,
            "arrival_times": arrival_times,
            "service_start_times": service_start_times,
        }

    def _validate_route(self, route: List[int]) -> None:
        expected = set(range(1, self.n_cities))
        actual = set(route)

        if actual != expected:
            raise ValueError(
                "Trasa musi zawierać dokładnie wszystkie miasta-klientów, "
                "czyli miasta 1, 2, ..., n-1, bez depotu 0."
            )

        if len(route) != len(expected):
            raise ValueError("Trasa zawiera duplikaty miast.")

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        penalty_lambda: float = 10.0,
    ) -> "TSPTWInstance":
        """
        Wczytuje instancję TSPTW z pliku CSV.

        Oczekiwany format:

            id,x,y,earliest,latest,service_time

        Miasto o id=0 jest traktowane jako depot.
        """

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku: {path}")

        df = pd.read_csv(path)

        required_columns = {
            "id",
            "x",
            "y",
            "earliest",
            "latest",
            "service_time",
        }

        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise ValueError(
                "Brakuje wymaganych kolumn w pliku CSV: "
                f"{sorted(missing_columns)}"
            )

        df = df.sort_values("id").reset_index(drop=True)

        expected_ids = list(range(len(df)))
        actual_ids = df["id"].astype(int).tolist()

        if actual_ids != expected_ids:
            raise ValueError(
                "Kolumna id musi zawierać kolejne wartości: "
                "0, 1, 2, ..., n-1. "
                f"Otrzymano: {actual_ids}"
            )

        cities = []

        for _, row in df.iterrows():
            city = City(
                id=int(row["id"]),
                x=float(row["x"]),
                y=float(row["y"]),
                earliest=float(row["earliest"]),
                latest=float(row["latest"]),
                service_time=float(row["service_time"]),
            )

            cities.append(city)

        return cls(
            cities=cities,
            penalty_lambda=penalty_lambda,
        )

    @classmethod
    def from_lib_file(
        cls,
        path: str | Path,
        penalty_lambda: float = 10.0,
    ) -> "TSPTWInstance":
        """
        Wczytuje instancję TSPTW w formacie benchmarkowym López-Ibáñez/Blum.

        Format:

            n
            macierz odległości/czasów n x n
            okna czasowe n x 2

        Ten format zwykle nie zawiera współrzędnych x,y.
        Dlatego współrzędne są generowane sztucznie wyłącznie do wizualizacji.
        Algorytm używa oryginalnej macierzy odległości z pliku.
        """

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku: {path}")

        text = path.read_text(encoding="utf-8", errors="replace")

        return cls.from_lib_text(
            text=text,
            penalty_lambda=penalty_lambda,
        )

    @classmethod
    def from_lib_url(
        cls,
        url: str,
        penalty_lambda: float = 10.0,
    ) -> "TSPTWInstance":
        """
        Wczytuje instancję TSPTW bezpośrednio z URL.

        Uwaga:
        To musi być bezpośredni link do konkretnego pliku z instancją,
        a nie link do strony z listą instancji.
        """

        with urllib.request.urlopen(url) as response:
            raw_data = response.read()

        text = raw_data.decode("utf-8", errors="replace")

        return cls.from_lib_text(
            text=text,
            penalty_lambda=penalty_lambda,
        )

    @classmethod
    def from_lib_text(
        cls,
        text: str,
        penalty_lambda: float = 10.0,
    ) -> "TSPTWInstance":
        """
        Parsuje tekst instancji benchmarkowej.

        Format:

            pierwsza liczba: n,
            kolejne n*n liczb: macierz odległości/czasów,
            kolejne 2*n liczb: okna czasowe earliest/latest.

        Linie komentarzy zaczynające się od # są ignorowane.
        """

        clean_lines = []

        for line in text.splitlines():
            line_without_comment = line.split("#", maxsplit=1)[0].strip()

            if line_without_comment:
                clean_lines.append(line_without_comment)

        clean_text = "\n".join(clean_lines)

        numbers = re.findall(r"-?\d+(?:\.\d+)?", clean_text)

        if not numbers:
            raise ValueError("Nie znaleziono żadnych danych liczbowych w pliku.")

        values = [float(number) for number in numbers]

        n = int(values[0])

        expected_length = 1 + n * n + 2 * n

        if len(values) < expected_length:
            raise ValueError(
                "Plik ma za mało danych liczbowych dla formatu benchmarkowego. "
                f"Oczekiwano co najmniej {expected_length} liczb, "
                f"otrzymano {len(values)}."
            )

        matrix_start = 1
        matrix_end = matrix_start + n * n

        matrix_values = values[matrix_start:matrix_end]
        distance_matrix = np.array(matrix_values, dtype=float).reshape((n, n))

        windows_start = matrix_end
        windows_end = windows_start + 2 * n

        window_values = values[windows_start:windows_end]

        cities = cls._create_artificial_cities_for_benchmark(
            n=n,
            window_values=window_values,
        )

        return cls(
            cities=cities,
            penalty_lambda=penalty_lambda,
            distance_matrix=distance_matrix,
        )

    @staticmethod
    def _create_artificial_cities_for_benchmark(
        n: int,
        window_values: list[float],
    ) -> List[City]:
        """
        Tworzy sztuczne współrzędne dla instancji benchmarkowych.

        Benchmarki López-Ibáñez/Blum zwykle nie mają współrzędnych x,y,
        tylko macierz odległości. Współrzędne służą więc wyłącznie
        do wizualizacji trasy.

        Depot ustawiamy w środku, a klientów rozmieszczamy na okręgu.
        """

        cities = []

        center_x = 50.0
        center_y = 50.0
        radius = 40.0

        for city_id in range(n):
            earliest = float(window_values[2 * city_id])
            latest = float(window_values[2 * city_id + 1])

            if city_id == 0:
                x = center_x
                y = center_y
            else:
                angle = 2.0 * math.pi * (city_id - 1) / max(1, n - 1)
                x = center_x + radius * math.cos(angle)
                y = center_y + radius * math.sin(angle)

            cities.append(
                City(
                    id=city_id,
                    x=x,
                    y=y,
                    earliest=earliest,
                    latest=latest,
                    service_time=0.0,
                )
            )

        return cities

    @classmethod
    def random(
        cls,
        n_customers: int,
        seed: int | None = None,
        penalty_lambda: float = 10.0,
        map_size: int = 100,
    ) -> "TSPTWInstance":
        """
        Generuje losową instancję TSPTW.

        Depot ma id=0.
        Klienci mają id od 1 do n_customers.
        """

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        cities = [
            City(
                id=0,
                x=map_size / 2,
                y=map_size / 2,
                earliest=0.0,
                latest=float("inf"),
                service_time=0.0,
            )
        ]

        for city_id in range(1, n_customers + 1):
            x = random.uniform(0, map_size)
            y = random.uniform(0, map_size)

            earliest = random.uniform(0, 150)
            window_width = random.uniform(40, 100)
            latest = earliest + window_width

            service_time = random.uniform(2, 10)

            cities.append(
                City(
                    id=city_id,
                    x=x,
                    y=y,
                    earliest=earliest,
                    latest=latest,
                    service_time=service_time,
                )
            )

        return cls(cities=cities, penalty_lambda=penalty_lambda)