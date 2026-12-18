"""Shared deterministic domain tools for the 3-agent Travel & Budget Concierge demos.

Every tool is framework-agnostic pure Python so all 4 frameworks (LangGraph/LangChain,
OpenAI Agents SDK, CrewAI, and AutoGen) wrap and execute the exact same underlying logic
and log visible `[TOOL CALL]` traces.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

DEFAULT_USER_PROMPT = (
    "Plan a 3-day business trip to Tokyo departing 2026-06-15 within a $2,500 budget. "
    "Find flight options and weather forecast, pick a hotel under $220/night plus one local "
    "cultural activity, compute the itemized budget, and verify corporate travel policy."
)

_FLIGHT_CATALOG: dict[str, list[dict[str, object]]] = {
    "tokyo": [
        {
            "airline": "ANA",
            "flight": "NH-107",
            "route": "SFO -> HND",
            "departure": "2026-06-15 11:45",
            "cabin": "Economy Plus",
            "round_trip_usd": 1180.0,
        },
        {
            "airline": "JAL",
            "flight": "JL-001",
            "route": "SFO -> HND",
            "departure": "2026-06-15 13:20",
            "cabin": "Economy",
            "round_trip_usd": 1090.0,
        },
    ],
    "london": [
        {
            "airline": "British Airways",
            "flight": "BA-284",
            "route": "SFO -> LHR",
            "departure": "2026-06-15 16:30",
            "cabin": "Economy",
            "round_trip_usd": 920.0,
        }
    ],
    "new york": [
        {
            "airline": "United",
            "flight": "UA-512",
            "route": "SFO -> EWR",
            "departure": "2026-06-15 08:15",
            "cabin": "Economy",
            "round_trip_usd": 460.0,
        }
    ],
}

_WEATHER_CATALOG: dict[str, dict[str, object]] = {
    "tokyo": {
        "condition": "Mild with light passing showers",
        "high_c": 25,
        "low_c": 18,
        "packing_tip": "Pack a compact umbrella and breathable blazer.",
    },
    "london": {
        "condition": "Partly cloudy and breezy",
        "high_c": 20,
        "low_c": 13,
        "packing_tip": "Bring a light trench coat.",
    },
    "new york": {
        "condition": "Sunny and warm",
        "high_c": 27,
        "low_c": 19,
        "packing_tip": "Light business attire and sunglasses.",
    },
}

_HOTEL_CATALOG: dict[str, list[dict[str, object]]] = {
    "tokyo": [
        {
            "name": "Hotel Niwa Tokyo",
            "neighborhood": "Chiyoda",
            "rating": 4.6,
            "nightly_usd": 195.0,
        },
        {
            "name": "Shibuya Stream Hotel",
            "neighborhood": "Shibuya",
            "rating": 4.5,
            "nightly_usd": 215.0,
        },
        {
            "name": "Park Hyatt Tokyo",
            "neighborhood": "Shinjuku",
            "rating": 4.9,
            "nightly_usd": 520.0,
        },
    ],
    "london": [
        {
            "name": "The Hoxton Holborn",
            "neighborhood": "Holborn",
            "rating": 4.5,
            "nightly_usd": 210.0,
        }
    ],
    "new york": [
        {
            "name": "Arlo Midtown",
            "neighborhood": "Midtown",
            "rating": 4.4,
            "nightly_usd": 205.0,
        }
    ],
}

_ACTIVITY_CATALOG: dict[str, list[dict[str, object]]] = {
    "tokyo": [
        {
            "name": "Meiji Jingu & Omotesando Architectural Walk",
            "category": "culture",
            "duration_hours": 2.5,
            "cost_usd": 35.0,
        },
        {
            "name": "teamLab Planets Digital Art Museum",
            "category": "art",
            "duration_hours": 2.0,
            "cost_usd": 42.0,
        },
    ],
    "london": [
        {
            "name": "British Museum Guided Highlights Tour",
            "category": "culture",
            "duration_hours": 2.5,
            "cost_usd": 40.0,
        }
    ],
    "new york": [
        {
            "name": "Metropolitan Museum of Art Evening Pass",
            "category": "culture",
            "duration_hours": 2.0,
            "cost_usd": 30.0,
        }
    ],
}


def _log_tool(agent_role: str, tool_name: str, args: dict[str, object], result: str) -> str:
    print(f"  [TOOL CALL | {agent_role}] {tool_name}({json.dumps(args)})")
    return result


def search_flights_impl(destination: str, departure_date: str = "2026-06-15") -> str:
    """Search round-trip flight options to a destination city on a given departure date."""
    key = destination.strip().lower()
    flights = _FLIGHT_CATALOG.get(
        key,
        [
            {
                "airline": "Global Air",
                "flight": "GA-402",
                "route": f"SFO -> {destination[:3].upper()}",
                "departure": f"{departure_date} 10:00",
                "cabin": "Economy",
                "round_trip_usd": 850.0,
            }
        ],
    )
    payload = json.dumps({"destination": destination, "date": departure_date, "options": flights})
    return _log_tool(
        "FlightWeatherAgent",
        "search_flights",
        {"destination": destination, "departure_date": departure_date},
        payload,
    )


def get_weather_forecast_impl(city: str, travel_date: str = "2026-06-15") -> str:
    """Get weather forecast and packing guidance for a city and travel date."""
    key = city.strip().lower()
    forecast = _WEATHER_CATALOG.get(
        key,
        {
            "condition": "Clear and mild",
            "high_c": 22,
            "low_c": 15,
            "packing_tip": "Standard business travel layers.",
        },
    )
    payload = json.dumps({"city": city, "date": travel_date, **forecast})
    return _log_tool(
        "FlightWeatherAgent",
        "get_weather_forecast",
        {"city": city, "travel_date": travel_date},
        payload,
    )


def search_hotels_impl(city: str, max_nightly_rate: float = 220.0) -> str:
    """Find hotels in a city filtered by maximum nightly USD rate."""
    key = city.strip().lower()
    hotels = _HOTEL_CATALOG.get(
        key,
        [
            {
                "name": f"Central Business Hotel {city}",
                "neighborhood": "Downtown",
                "rating": 4.3,
                "nightly_usd": min(max_nightly_rate, 180.0),
            }
        ],
    )
    eligible = [h for h in hotels if float(h["nightly_usd"]) <= float(max_nightly_rate)]
    payload = json.dumps(
        {
            "city": city,
            "max_nightly_rate": max_nightly_rate,
            "eligible_hotels": eligible,
        }
    )
    return _log_tool(
        "HotelActivityAgent",
        "search_hotels",
        {"city": city, "max_nightly_rate": max_nightly_rate},
        payload,
    )


def get_local_activities_impl(city: str, interest: str = "culture") -> str:
    """Fetch curated local activities for a city matching a traveler interest."""
    key = city.strip().lower()
    activities = _ACTIVITY_CATALOG.get(
        key,
        [
            {
                "name": f"{city} Historic District Walking Tour",
                "category": interest,
                "duration_hours": 2.0,
                "cost_usd": 30.0,
            }
        ],
    )
    payload = json.dumps({"city": city, "interest": interest, "activities": activities})
    return _log_tool(
        "HotelActivityAgent",
        "get_local_activities",
        {"city": city, "interest": interest},
        payload,
    )


def calculate_trip_budget_impl(
    flight_cost: float,
    hotel_nightly_rate: float,
    nights: int = 3,
    activities_cost: float = 35.0,
) -> str:
    """Calculate itemized subtotal, estimated 12% taxes/fees, and grand total in USD."""
    lodging = round(float(hotel_nightly_rate) * int(nights), 2)
    subtotal = round(float(flight_cost) + lodging + float(activities_cost), 2)
    taxes_and_fees = round(subtotal * 0.12, 2)
    grand_total = round(subtotal + taxes_and_fees, 2)
    payload = json.dumps(
        {
            "flight_usd": float(flight_cost),
            "lodging_usd": lodging,
            "nights": int(nights),
            "activities_usd": float(activities_cost),
            "subtotal_usd": subtotal,
            "taxes_and_fees_usd": taxes_and_fees,
            "grand_total_usd": grand_total,
        }
    )
    return _log_tool(
        "BudgetCoordinatorAgent",
        "calculate_trip_budget",
        {
            "flight_cost": flight_cost,
            "hotel_nightly_rate": hotel_nightly_rate,
            "nights": nights,
            "activities_cost": activities_cost,
        },
        payload,
    )


def check_travel_policy_impl(
    total_cost: float,
    destination: str = "Tokyo",
    trip_days: int = 3,
) -> str:
    """Validate whether total trip cost complies with corporate travel policy."""
    cap_usd = 2500.0
    if float(total_cost) <= cap_usd:
        status = "APPROVED"
        note = f"Within standard ${cap_usd:,.0f} international travel cap for {trip_days} days."
    elif float(total_cost) <= 3200.0:
        status = "REQUIRES_MANAGER_APPROVAL"
        note = f"Exceeds standard ${cap_usd:,.0f} cap; manager sign-off needed."
    else:
        status = "REJECTED_OVER_CAP"
        note = "Exceeds maximum policy threshold ($3,200)."

    payload = json.dumps(
        {
            "destination": destination,
            "trip_days": trip_days,
            "total_cost_usd": float(total_cost),
            "policy_cap_usd": cap_usd,
            "status": status,
            "note": note,
        }
    )
    return _log_tool(
        "BudgetCoordinatorAgent",
        "check_travel_policy",
        {"total_cost": total_cost, "destination": destination, "trip_days": trip_days},
        payload,
    )


@dataclass(frozen=True)
class TravelerProfile:
    """Traveler preferences used by triage/coordinator agents."""

    traveler_id: str
    home_airport: str
    preferred_cabin: str
    budget_cap_usd: float


def lookup_traveler_profile_impl(traveler_id: str = "EMP-1042") -> str:
    """Look up traveler profile, home airport, and budget limit."""
    profile = TravelerProfile(
        traveler_id=traveler_id,
        home_airport="SFO",
        preferred_cabin="Economy",
        budget_cap_usd=2500.0,
    )
    payload = json.dumps(
        {
            "traveler_id": profile.traveler_id,
            "home_airport": profile.home_airport,
            "preferred_cabin": profile.preferred_cabin,
            "budget_cap_usd": profile.budget_cap_usd,
        }
    )
    return _log_tool(
        "TriageCoordinatorAgent",
        "lookup_traveler_profile",
        {"traveler_id": traveler_id},
        payload,
    )


def extract_city(text: str) -> str:
    """Extract supported destination city name from free text (defaulting to Tokyo)."""
    lower = text.lower()
    for city in ("Tokyo", "London", "New York"):
        if city.lower() in lower:
            return city
    return "Tokyo"


def extract_budget_numbers(history_text: str) -> dict[str, float]:
    """Extract flight, hotel, activity, and grand-total prices from JSON or summary outputs."""
    flight_cost = 1090.0
    hotel_rate = 195.0
    activity_cost = 35.0

    flight_matches = re.findall(r'"round_trip_usd":\s*([0-9]+(?:\.[0-9]+)?)', history_text)
    if not flight_matches:
        flight_matches = re.findall(r'\$([0-9]+(?:\.[0-9]+)?)\s*round-trip', history_text)
    if flight_matches:
        flight_cost = min(float(x) for x in flight_matches)

    hotel_matches = re.findall(r'"nightly_usd":\s*([0-9]+(?:\.[0-9]+)?)', history_text)
    if not hotel_matches:
        hotel_matches = re.findall(r'\$([0-9]+(?:\.[0-9]+)?)/night', history_text)
    if hotel_matches:
        hotel_rate = min(float(x) for x in hotel_matches)

    act_matches = re.findall(r'"cost_usd":\s*([0-9]+(?:\.[0-9]+)?)', history_text)
    if not act_matches:
        act_matches = re.findall(r'cultural activity\s*\(\$([0-9]+(?:\.[0-9]+)?)\)', history_text)
    if act_matches:
        activity_cost = float(act_matches[0])

    computed_total = round((flight_cost + hotel_rate * 3 + activity_cost) * 1.12, 2)
    total_matches = re.findall(r'"grand_total_usd":\s*([0-9]+(?:\.[0-9]+)?)', history_text)
    grand_total = float(total_matches[-1]) if total_matches else computed_total

    return {
        "flight_cost": flight_cost,
        "hotel_rate": hotel_rate,
        "activity_cost": activity_cost,
        "grand_total": grand_total,
    }
