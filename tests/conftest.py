"""Synthetic fixtures shared by pipeline unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from faker import Faker

from src.config import RANDOM_SEED

np.random.seed(RANDOM_SEED)
Faker.seed(RANDOM_SEED)


@pytest.fixture
def synthetic_encounters() -> pd.DataFrame:
    """Create at least 500 synthetic encounter records with noise."""
    faker = Faker()
    row_count = 600
    age_brackets = [
        "[0-10)",
        "[10-20)",
        "[20-30)",
        "[30-40)",
        "[40-50)",
        "[50-60)",
        "[60-70)",
        "[70-80)",
        "[80-90)",
        "[90-100)",
    ]
    races = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]
    diagnoses = ["250.00", "410", "401", "V10", "E812", "999"]

    rows = []
    for index in range(row_count):
        rows.append(
            {
                "encounter_id": 100000 + index,
                "patient_nbr": 500000 + (index // 2),
                "race": np.random.choice(races, p=[0.75, 0.12, 0.08, 0.03, 0.02]),
                "gender": (
                    "Unknown/Invalid"
                    if index % 37 == 0
                    else ("Male" if index % 2 == 0 else "Female")
                ),
                "age": np.random.choice(age_brackets),
                "weight": "?" if index % 3 == 0 else "[70-80)",
                "payer_code": "?" if index % 4 == 0 else "MC",
                "medical_specialty": "?" if index % 5 == 0 else "Cardiology",
                "admission_type_id": str(np.random.choice([1, 2, 3, 6, 7])),
                "discharge_disposition_id": str(
                    np.random.choice([1, 3, 11, 13, 14, 19, 20, 21])
                ),
                "admission_source_id": str(np.random.choice([1, 7, 17])),
                "time_in_hospital": np.random.randint(1, 15),
                "num_lab_procedures": np.random.randint(0, 100),
                "num_procedures": np.random.randint(0, 6),
                "num_medications": np.random.randint(0, 30),
                "number_outpatient": np.random.randint(0, 5),
                "number_emergency": np.random.randint(0, 5),
                "number_inpatient": np.random.randint(0, 5),
                "diag_1": np.random.choice(diagnoses),
                "diag_2": np.random.choice(diagnoses),
                "diag_3": np.random.choice(diagnoses),
                "number_diagnoses": np.random.randint(1, 16),
                "max_glu_serum": "None",
                "A1Cresult": "None",
                "change": "Ch",
                "diabetesMed": "Yes",
                "examide": "No",
                "citoglipton": "No",
                "metformin": np.random.choice(["No", "Steady", "Up", "Down"]),
                "insulin": np.random.choice(["No", "Steady", "Up", "Down"]),
                "readmitted": "<30" if index % 20 == 0 else np.random.choice([">30", "NO"]),
            }
        )
    frame = pd.DataFrame(rows)
    frame.loc[0, "race"] = "?"
    frame.loc[1, "email"] = faker.email()
    return frame
