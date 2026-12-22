"""Plain-language dashboard copy."""

from __future__ import annotations


OVERVIEW_TITLE = "30-Day Readmission Risk Dashboard"
OVERVIEW_PROBLEM = (
    "A hospital readmission happens when a patient returns after a recent discharge. "
    "A 30-day readmission can reflect illness severity, care transitions, access to "
    "care, or other factors. This dashboard describes a research model's view of that risk."
)
OVERVIEW_AUDIENCE = (
    "The dashboard is for hospital administrators, care-coordination leads, "
    "and ethics and compliance stakeholders."
)
OVERVIEW_DECISIONS = (
    "The model is designed to support review of discharge records. It does not "
    "make a patient-level care decision or replace clinical judgment."
)
OVERVIEW_PLAIN_LANGUAGE = [
    "The model reads selected information recorded during a hospital stay and in the "
    "patient's earlier hospital history.",
    "It produces a score for the estimated 30-day readmission pattern.",
    "A higher score places a discharge in a higher relative risk position.",
    "The score describes model associations, not a confirmed diagnosis or a promise "
    "that a patient will return.",
    "The displayed band and percentile compare the score with a validation group.",
    "Human review is required, and the model is not for clinical use.",
]

MODEL_RESULTS_INTRO = (
    "These results describe the held-out test group. Counts and rates come from "
    "Module 4 saved outputs."
)
CALIBRATION_NOTE = (
    "Class weighting makes the raw probability less reliable as a real-world percentage. "
    "The dashboard therefore uses relative risk bands and percentiles instead of "
    "presenting the probability as a percentage."
)

FEATURE_LABELS = {
    "number_inpatient": "Number of inpatient stays in the prior year",
    "number_emergency": "Emergency visits in the prior year",
    "number_outpatient": "Outpatient visits in the prior year",
    "time_in_hospital": "Length of the current hospital stay",
    "num_medications": "Number of medications recorded",
    "number_diagnoses": "Number of recorded diagnoses",
    "A1Cresult": "A1C test result",
    "change": "Change in diabetes medications",
    "diabetesMed": "Diabetes medication recorded",
    "diag_1_group": "Primary diagnosis group",
    "age": "Age bracket",
    "payer_code_missing": "Insurance information not recorded",
    "medical_specialty_missing": "Medical specialty not recorded",
}

FEATURE_CONTEXT = {
    "number_inpatient": "recorded history (cannot be changed after discharge)",
    "number_emergency": "recorded history (cannot be changed after discharge)",
    "number_outpatient": "recorded history (cannot be changed after discharge)",
    "time_in_hospital": "recorded history (cannot be changed after discharge)",
    "number_diagnoses": "recorded history (cannot be changed after discharge)",
    "A1Cresult": "care-related (can vary)",
    "num_medications": "care-related (can vary)",
    "change": "care-related (can vary)",
    "diabetesMed": "care-related (can vary)",
    "diag_1_group": "recorded history (cannot be changed after discharge)",
    "age": "recorded history (cannot be changed after discharge)",
}
