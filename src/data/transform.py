"""Target creation, clinical grouping, feature engineering, and feature specification."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import AGE_BRACKETS, FEATURE_SPEC, MEDICATION_COLUMNS
from src.governance.audit_logger import audited


def create_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Create readmit_30d and remove the original label to prevent leakage."""
    transformed = frame.copy()
    if "readmitted" not in transformed:
        raise KeyError("Missing required column: readmitted")
    invalid = set(transformed["readmitted"].dropna()) - {"<30", ">30", "NO"}
    if invalid:
        raise ValueError(f"Unexpected readmitted values: {sorted(invalid)}")
    transformed["readmit_30d"] = transformed["readmitted"].eq("<30").astype("int8")
    return transformed.drop(columns=["readmitted"])


def group_icd9(code: object) -> str:
    """Map a diagnosis code to a bounded clinical category."""
    if pd.isna(code):
        return "other"
    text = str(code).strip()
    if text.startswith("250"):
        return "diabetes"
    if text.startswith(("390", "391", "392", "393", "394", "395", "396",
                       "397", "398", "399", "400", "401", "402", "403",
                       "404", "405", "410", "411", "412", "413", "414",
                       "415", "416", "417", "418", "419", "420", "421",
                       "422", "423", "424", "425", "426", "427", "428",
                       "429", "430", "431", "432", "433", "434", "435",
                       "436", "437", "438", "439", "440", "441", "442",
                       "443", "444", "445", "446", "447", "448", "449")):
        return "circulatory"
    if text.startswith(("460", "461", "462", "463", "464", "465", "466",
                       "470", "480", "481", "482", "483", "484", "485",
                       "486", "487", "488", "489", "490", "491", "492",
                       "493", "494", "495", "496", "497", "498", "499")):
        return "respiratory"
    if text.startswith(tuple(str(number) for number in range(520, 580))):
        return "digestive"
    if text.startswith(("800", "801", "802", "803", "804", "805", "806",
                       "807", "808", "809", "810", "811", "812", "813",
                       "814", "815", "816", "817", "818", "819", "820",
                       "821", "822", "823", "824", "825", "826", "827",
                       "828", "829", "830", "831", "832", "833", "834",
                       "835", "836", "837", "838", "839", "840", "841",
                       "842", "843", "844", "845", "846", "847", "848",
                       "849")):
        return "injury"
    if text.startswith(tuple(str(number) for number in range(710, 740))):
        return "musculoskeletal"
    if text.startswith(tuple(str(number) for number in range(580, 630))):
        return "genitourinary"
    if text.startswith(tuple(str(number) for number in range(140, 240))):
        return "neoplasms"
    if text.startswith(("V", "E")):
        return "other"
    return "other"


def map_diagnosis_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace raw diagnoses with clinical groups."""
    transformed = frame.copy()
    for column in ("diag_1", "diag_2", "diag_3"):
        if column in transformed:
            transformed[f"{column}_group"] = transformed[column].map(group_icd9)
            transformed = transformed.drop(columns=[column])
    return transformed


def add_age_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep age bracket and add a numeric midpoint feature."""
    transformed = frame.copy()
    if "age" not in transformed:
        raise KeyError("Missing required column: age")
    midpoint_map = {
        bracket: float(bracket[1:-1].split("-")[0]) + 5.0
        for bracket in AGE_BRACKETS
    }
    transformed["age_midpoint"] = transformed["age"].map(midpoint_map)
    return transformed


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add medication and prior-visit features."""
    transformed = frame.copy()
    medication_columns = [
        column for column in MEDICATION_COLUMNS if column in transformed
    ]
    if medication_columns:
        transformed["active_diabetes_medication_count"] = (
            transformed[medication_columns]
            .isin(["Steady", "Up", "Down"])
            .sum(axis=1)
            .astype("int16")
        )
    transformed["medication_change_count"] = (
        transformed["change"].eq("Ch").astype("int8")
        if "change" in transformed
        else pd.Series(0, index=transformed.index, dtype="int8")
    )
    visit_columns = [
        column
        for column in ("number_outpatient", "number_emergency", "number_inpatient")
        if column in transformed
    ]
    transformed["total_prior_visits"] = (
        transformed[visit_columns].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
        if visit_columns
        else pd.Series(0, index=transformed.index, dtype="int64")
    )
    transformed["a1c_tested"] = (
        transformed["A1Cresult"].ne("None").astype("int8")
        if "A1Cresult" in transformed
        else pd.Series(0, index=transformed.index, dtype="int8")
    )
    transformed["glucose_tested"] = (
        transformed["max_glu_serum"].ne("None").astype("int8")
        if "max_glu_serum" in transformed
        else pd.Series(0, index=transformed.index, dtype="int8")
    )
    return transformed


def build_feature_spec(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Export un-fitted numeric, categorical, and ordinal feature lists."""
    excluded = {
        "readmit_30d",
        "encounter_id",
        "patient_nbr",
        "enc_pseudo_id",
        "pat_pseudo_id",
    }
    sensitive = {"race", "gender", "age"}
    numeric: list[str] = []
    categorical: list[str] = []
    ordinal: list[str] = []
    ordinal_columns = {"age", "age_midpoint"}

    for column in frame.columns:
        if column in excluded:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            if column not in ordinal_columns:
                numeric.append(column)
        elif column in ordinal_columns:
            ordinal.append(column)
        else:
            categorical.append(column)
    return {
        "numeric": numeric,
        "categorical": categorical,
        "ordinal": ordinal,
        "sensitive": sorted(sensitive.intersection(frame.columns)),
        "target": "readmit_30d",
    }


@audited("TRANSFORM", "cleaned_interim", FEATURE_SPEC)
def transform_data(
    frame: pd.DataFrame,
    feature_spec_path: str | Path = FEATURE_SPEC,
) -> pd.DataFrame:
    """Run the transformation pipeline and write a feature specification."""
    transformed = create_target(frame)
    transformed = map_diagnosis_columns(transformed)
    transformed = add_age_features(transformed)
    transformed = engineer_features(transformed)

    spec = build_feature_spec(transformed)
    path = Path(feature_spec_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return transformed
