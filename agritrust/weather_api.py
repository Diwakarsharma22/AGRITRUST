"""Free Open-Meteo geocoding and short-range forecast client."""

from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Dict, List
import unicodedata

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_DOCS_URL = "https://open-meteo.com/en/docs"


class WeatherLookupError(RuntimeError):
    """Raised when a location or forecast cannot be retrieved from Open-Meteo."""


def _normalize_location(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(
        char
        for char in normalized.casefold()
        if not unicodedata.combining(char) and char.isalnum()
    )


def _request_json(url: str, params: Dict[str, Any], description: str) -> Dict[str, Any]:
    try:
        response = requests.get(url, params=params, timeout=(5, 15))
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise WeatherLookupError(f"Open-Meteo {description} request failed: {exc}") from exc

    if not isinstance(payload, dict):
        raise WeatherLookupError(f"Open-Meteo returned an invalid {description} response.")
    return payload


def fetch_india_forecast(location: str) -> Dict[str, Any]:
    """Resolve a city/district and fetch its seven-day forecast without an API key."""
    location_parts = [part.strip() for part in location.split(",") if part.strip()]
    if len(location_parts) < 2:
        raise WeatherLookupError(
            "Enter a city or district and state, for example 'Ludhiana, Punjab', "
            "so the forecast is tied to the correct place."
        )

    place_name, state_name = location_parts[0], location_parts[1]
    geocoding = _request_json(
        GEOCODING_URL,
        {
            "name": place_name,
            "count": 10,
            "language": "en",
            "format": "json",
            "countryCode": "IN",
        },
        "location lookup",
    )
    results = geocoding.get("results", [])
    if not isinstance(results, list):
        raise WeatherLookupError("Open-Meteo returned malformed location results.")

    place_key = _normalize_location(place_name)
    state_key = _normalize_location(state_name)
    exact_matches = [
        item for item in results
        if isinstance(item, dict)
        and _normalize_location(str(item.get("name", ""))) == place_key
        and _normalize_location(str(item.get("admin1", ""))) == state_key
    ]
    if exact_matches:
        place = exact_matches[0]
    else:
        city_matches = [
            item for item in results
            if isinstance(item, dict)
            and _normalize_location(str(item.get("name", ""))) == place_key
        ]
        state_scores = [
            (
                SequenceMatcher(
                    None,
                    state_key,
                    _normalize_location(str(item.get("admin1", ""))),
                ).ratio(),
                item,
            )
            for item in city_matches
        ]
        best_score = max((score for score, _ in state_scores), default=0.0)
        best_matches = [item for score, item in state_scores if score == best_score]
        best_states = {
            _normalize_location(str(item.get("admin1", "")))
            for item in best_matches
        }
        if best_score >= 0.78 and len(best_states) == 1:
            place = best_matches[0]
        else:
            place = None

    if place is None:
        raise WeatherLookupError(
            f"Could not match '{location}' to an Indian city or district. "
            "Check the spelling and use the format 'City or district, State'."
        )
    try:
        latitude = float(place["latitude"])
        longitude = float(place["longitude"])
    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherLookupError("Open-Meteo location result did not include coordinates.") from exc

    forecast = _request_json(
        FORECAST_URL,
        {
            "latitude": latitude,
            "longitude": longitude,
            "daily": (
                "temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max,precipitation_sum"
            ),
            "forecast_days": 7,
            "timezone": "auto",
        },
        "forecast",
    )
    daily = forecast.get("daily")
    if not isinstance(daily, dict) or not isinstance(daily.get("time"), list):
        raise WeatherLookupError("Open-Meteo forecast response did not include daily data.")

    dates: List[str] = daily["time"]
    daily_units = forecast.get("daily_units", {})

    def value_at(field: str, index: int) -> Any:
        values = daily.get(field)
        return values[index] if isinstance(values, list) and index < len(values) else None

    days = [
        {
            "date": date,
            "temperature_max": value_at("temperature_2m_max", index),
            "temperature_min": value_at("temperature_2m_min", index),
            "precipitation_probability_max": value_at("precipitation_probability_max", index),
            "precipitation_sum": value_at("precipitation_sum", index),
        }
        for index, date in enumerate(dates)
    ]
    if not days:
        raise WeatherLookupError("Open-Meteo returned an empty forecast.")

    return {
        "provider": "Open-Meteo",
        "location": f"{place.get('name', place_name)}, {place.get('admin1', state_name)}, India",
        "latitude": latitude,
        "longitude": longitude,
        "timezone": forecast.get("timezone", place.get("timezone", "")),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "daily": days,
        "units": {
            "temperature": daily_units.get("temperature_2m_max", "°C"),
            "precipitation_probability": daily_units.get("precipitation_probability_max", "%"),
            "precipitation": daily_units.get("precipitation_sum", "mm"),
        },
        "source_url": OPEN_METEO_DOCS_URL,
        "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)",
    }
