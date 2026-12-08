
import os
import requests
import pandas as pd
import streamlit as st

from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.openaq.org/v3"

API_KEY = os.getenv("OPENAQ_API_KEY")

def get_headers():
    if not API_KEY:
        raise ValueError(
            "OpenAQ API key not found. Check your .env file."
        )

    return {"X-API-Key": API_KEY}


def api_get(endpoint, params=None):
    url = f"{BASE_URL}/{endpoint}"

    response = requests.get(
        url,
        headers=get_headers(),
        params=params,
        timeout=30
    )

    if response.status_code == 401:
        raise ValueError("Invalid or unauthorized API key.")

    if response.status_code == 403:
        raise ValueError("API access forbidden. Check your API key.")

    if response.status_code == 429:
        raise ValueError("API rate limit reached. Try again later.")

    response.raise_for_status()

    return response.json()


@st.cache_data(ttl=3600)
def get_locations():
    """Get monitoring locations in the Philippines."""

    all_locations = []
    page = 1

    while True:
        data = api_get(
            "locations",
            {
                "iso": "PH",
                "limit": 1000,
                "page": page
            }
        )

        results = data.get("results", [])
        all_locations.extend(results)

        if len(results) < 1000:
            break

        page += 1

    return all_locations


@st.cache_data(ttl=3600)
def get_sensors(location_id):
    """Get sensors available at a selected location."""

    data = api_get(
        f"locations/{location_id}/sensors",
        {"limit": 1000}
    )

    return data.get("results", [])


def get_hourly_data(sensor_id, start_date, end_date):
    """Get hourly readings for a sensor."""

    all_records = []
    page = 1

    while True:
        data = api_get(
            f"sensors/{sensor_id}/hours",
            {
                "datetime_from": start_date,
                "datetime_to": end_date,
                "limit": 1000,
                "page": page
            }
        )

        results = data.get("results", [])
        all_records.extend(results)

        if len(results) < 1000:
            break

        page += 1

    return all_records


def extract_datetime(record):
    """Handle OpenAQ timestamp formats."""

    period = record.get("period", {})

    if isinstance(period, dict):
        dt = period.get("datetimeFrom", {})
        if isinstance(dt, dict):
            return dt.get("utc")

    dt = record.get("datetime", {})

    if isinstance(dt, dict):
        return dt.get("utc")

    return dt if isinstance(dt, str) else None



def build_dataset(sensors, start_date, end_date):
    """Combine sensor readings by timestamp and parameter."""

    all_rows = []

    for sensor in sensors:
        sensor_id = sensor.get("id")
        parameter = sensor.get("parameter", {})
        parameter_name = parameter.get("name", "unknown")

        if not sensor_id:
            continue

        records = get_hourly_data(
            sensor_id,
            start_date,
            end_date
        )

        for record in records:
            timestamp = extract_datetime(record)

            if timestamp is None:
                continue

            all_rows.append({
                "datetime": timestamp,
                "parameter": parameter_name,
                "value": record.get("value")
            })

    if not all_rows:
        return pd.DataFrame()

    long_data = pd.DataFrame(all_rows)

    long_data["value"] = pd.to_numeric(
        long_data["value"],
        errors="coerce"
    )

    long_data = long_data.dropna(subset=["value"])

    dataset = long_data.pivot_table(
        index="datetime",
        columns="parameter",
        values="value",
        aggfunc="mean"
    ).reset_index()

    dataset.columns.name = None

    dataset["datetime"] = pd.to_datetime(
        dataset["datetime"],
        utc=True
    )

    return dataset.sort_values("datetime").reset_index(drop=True)
