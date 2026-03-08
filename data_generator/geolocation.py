"""
data_generator/geolocation.py
──────────────────────────────
City geolocation data and utility functions for computing travel distances
and detecting impossible travel (e.g., London → Tokyo in 5 minutes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class City:
    name: str
    country: str
    latitude: float
    longitude: float
    timezone: str
    risk_score: float = 0.0  # Higher = more fraud activity historically


# Representative city dataset (production: use MaxMind GeoIP2 database)
CITIES: list[City] = [
    City("New York", "US", 40.7128, -74.0060, "America/New_York", 0.20),
    City("Los Angeles", "US", 34.0522, -118.2437, "America/Los_Angeles", 0.25),
    City("Chicago", "US", 41.8781, -87.6298, "America/Chicago", 0.22),
    City("Houston", "US", 29.7604, -95.3698, "America/Chicago", 0.18),
    City("Miami", "US", 25.7617, -80.1918, "America/New_York", 0.28),
    City("Las Vegas", "US", 36.1699, -115.1398, "America/Los_Angeles", 0.35),
    City("London", "GB", 51.5074, -0.1278, "Europe/London", 0.15),
    City("Paris", "FR", 48.8566, 2.3522, "Europe/Paris", 0.14),
    City("Berlin", "GB", 52.5200, 13.4050, "Europe/Berlin", 0.12),
    City("Madrid", "ES", 40.4168, -3.7038, "Europe/Madrid", 0.15),
    City("Amsterdam", "NL", 52.3676, 4.9041, "Europe/Amsterdam", 0.18),
    City("Dubai", "AE", 25.2048, 55.2708, "Asia/Dubai", 0.30),
    City("Singapore", "SG", 1.3521, 103.8198, "Asia/Singapore", 0.20),
    City("Tokyo", "JP", 35.6762, 139.6503, "Asia/Tokyo", 0.10),
    City("Sydney", "AU", -33.8688, 151.2093, "Australia/Sydney", 0.14),
    City("Moscow", "RU", 55.7558, 37.6176, "Europe/Moscow", 0.38),
    City("Lagos", "NG", 6.5244, 3.3792, "Africa/Lagos", 0.45),
    City("Mumbai", "IN", 19.0760, 72.8777, "Asia/Kolkata", 0.22),
    City("São Paulo", "BR", -23.5505, -46.6333, "America/Sao_Paulo", 0.32),
    City("Mexico City", "MX", 19.4326, -99.1332, "America/Mexico_City", 0.30),
    City("Toronto", "CA", 43.6532, -79.3832, "America/Toronto", 0.12),
    City("Seoul", "KR", 37.5665, 126.9780, "Asia/Seoul", 0.13),
    City("Shanghai", "CN", 31.2304, 121.4737, "Asia/Shanghai", 0.18),
    City("Hong Kong", "HK", 22.3193, 114.1694, "Asia/Hong_Kong", 0.22),
    City("Bangkok", "TH", 13.7563, 100.5018, "Asia/Bangkok", 0.28),
]

# Lookup table for fast access
CITY_MAP: dict[str, City] = {c.name: c for c in CITIES}


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great-circle distance between two points on Earth.
    Uses the Haversine formula, accurate to ~0.5% for most distances.

    Returns: distance in kilometers.
    """
    R = 6371.0  # Earth radius in km

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c


def is_impossible_travel(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    elapsed_seconds: float,
    max_speed_kmh: float = 900.0,
) -> bool:
    """
    Detect impossible travel between two geolocations.

    A transaction is flagged as impossible travel if the distance between
    two consecutive transactions implies a required speed that exceeds
    `max_speed_kmh` (default: 900 km/h, slightly above commercial aviation).

    This is a key feature used by Visa and Mastercard fraud detection.

    Args:
        lat1, lon1: Previous transaction location
        lat2, lon2: Current transaction location
        elapsed_seconds: Time between the two transactions
        max_speed_kmh: Speed threshold (default 900 km/h)

    Returns: True if travel is physically impossible
    """
    if elapsed_seconds <= 0:
        return lat1 != lat2 or lon1 != lon2  # Same-instant, different location

    distance_km = haversine_distance_km(lat1, lon1, lat2, lon2)
    elapsed_hours = elapsed_seconds / 3600.0

    if elapsed_hours < 1e-6:
        return distance_km > 1.0  # Any perceptible distance in microseconds

    required_speed_kmh = distance_km / elapsed_hours
    return required_speed_kmh > max_speed_kmh


def get_random_city(rng, high_risk_bias: bool = False) -> City:
    """
    Select a random city from the dataset.

    Args:
        rng: numpy.random.Generator instance (for reproducibility)
        high_risk_bias: If True, weight selection toward high-risk cities
    """
    if high_risk_bias:
        weights = [c.risk_score + 0.01 for c in CITIES]
        total = sum(weights)
        probs = [w / total for w in weights]
        idx = rng.choice(len(CITIES), p=probs)
    else:
        idx = rng.integers(0, len(CITIES))
    return CITIES[int(idx)]


def get_city_by_name(name: str) -> Optional[City]:
    return CITY_MAP.get(name)
