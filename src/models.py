from dataclasses import dataclass


@dataclass(frozen=True)
class City:
    """
    Reprezentuje miasto/klienta w problemie TSPTW.

    id:
        Identyfikator miasta. Zakładamy, że id odpowiada indeksowi w liście miast.

    x, y:
        Współrzędne miasta na płaszczyźnie.

    earliest:
        Najwcześniejszy dopuszczalny czas rozpoczęcia obsługi.

    latest:
        Najpóźniejszy preferowany czas rozpoczęcia obsługi.

    service_time:
        Czas obsługi klienta.
    """

    id: int
    x: float
    y: float
    earliest: float = 0.0
    latest: float = float("inf")
    service_time: float = 0.0