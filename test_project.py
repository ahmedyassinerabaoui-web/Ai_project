
from functools import lru_cache

import joblib
import pandas as pd

# Expected dataset columns
EXPECTED_COLUMNS = [
    "age",
    "distance_km",
    "service_type",
    "day_of_week",
    "hour",
    "lead_time_days",
    "reminder_sent",
    "past_no_shows",
    "employment_status",
    "has_email",
    "no_show"
]

# Example profiles for testing
SAFE = {
    "age": 65,
    "distance_km": 2.0,
    "service_type": "passport",
    "day_of_week": "Wed",
    "hour": 11,
    "lead_time_days": 3,
    "reminder_sent": 1,
    "past_no_shows": 0,
    "employment_status": "retired",
    "has_email": 1
}

RISKY = {
    "age": 22,
    "distance_km": 25.0,
    "service_type": "civil_registry",
    "day_of_week": "Mon",
    "hour": 8,
    "lead_time_days": 45,
    "reminder_sent": 0,
    "past_no_shows": 3,
    "employment_status": "student",
    "has_email": 0
}

MIDDLE = {
    "age": 40,
    "distance_km": 8.0,
    "service_type": "id_card",
    "day_of_week": "Tue",
    "hour": 10,
    "lead_time_days": 14,
    "reminder_sent": 0,
    "past_no_shows": 0,
    "employment_status": "employed",
    "has_email": 1
}


@lru_cache(maxsize=None)
def load_data():
    return pd.read_csv("appointments.csv")


@lru_cache(maxsize=None)
def load_model():
    return joblib.load("best_model.joblib")


def prob(profile):
    return float(
        load_model().predict_proba(
            pd.DataFrame([profile])
        )[0, 1]
    )


# -------------------------
# 1. DATA TESTS
# -------------------------

def test_file_has_expected_columns():
    assert list(load_data().columns) == EXPECTED_COLUMNS


def test_file_is_not_tiny():
    assert len(load_data()) > 1000


def test_target_is_binary():
    assert set(load_data()["no_show"].unique()) == {0, 1}


def test_binary_columns_only_contain_0_and_1():
    for col in ["reminder_sent", "has_email"]:
        assert set(load_data()[col].dropna().unique()) <= {0, 1}


def test_values_are_in_plausible_ranges():
    data = load_data()

    assert data["age"].dropna().between(18, 100).all()
    assert data["hour"].dropna().between(8, 16).all()
    assert (data["lead_time_days"].dropna() >= 0).all()
    assert (data["past_no_shows"].dropna() >= 0).all()


# -------------------------
# 2. MODEL TESTS
# -------------------------

def test_prediction_is_a_probability():
    assert 0.0 <= prob(MIDDLE) <= 1.0


def test_risky_profile_scores_higher_than_safe_profile():
    assert prob(RISKY) > prob(MIDDLE) > prob(SAFE)


def test_sending_a_reminder_does_not_increase_risk():
    with_reminder = {**MIDDLE, "reminder_sent": 1}

    assert prob(with_reminder) <= prob(MIDDLE)
