# Module 4 Prediction API

Start the API:

```bash
make serve
```

Open `http://localhost:8000/docs` for the generated OpenAPI documentation.

Example request:

```json
{
  "age": "[70-80)",
  "admission_type_id": 1,
  "admission_source_id": 7,
  "time_in_hospital": 4,
  "payer_code": "MC",
  "medical_specialty": "Cardiology",
  "num_lab_procedures": 40,
  "num_procedures": 1,
  "num_medications": 12,
  "number_outpatient": 0,
  "number_emergency": 0,
  "number_inpatient": 1,
  "number_diagnoses": 9,
  "A1Cresult": "None",
  "change": "Ch",
  "diabetesMed": "Yes"
}
```

The request schema contains exactly the model feature fields. Unknown fields and
identifier fields such as `patient_nbr` or `encounter_id` are rejected. Batch
requests accept 1-100 records and return only predictions and aggregate SHAP
driver names.

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":"[70-80)","admission_type_id":1}'
```

The API does not log feature values or identifiers. Privacy audit entries contain
only timestamp, model version, status, and risk band.
