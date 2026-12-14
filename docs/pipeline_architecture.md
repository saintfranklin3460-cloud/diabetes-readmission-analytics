# Pipeline Architecture

```mermaid
flowchart LR
  A[UCI diabetic_data.csv] --> B[Ingestion]
  A2[UCI IDs_mapping.csv] --> E[ID integration]
  B --> C[Cleaning]
  C --> D[Transformation]
  D --> E
  E --> F[Anonymisation]
  F --> G[Validation]
  G --> H[Representation bias detection]
  H --> I[Processed export]
  I --> J[Lineage and feature spec]
```

Raw files are read-only and DVC-tracked. Interim files remain local or DVC-managed.
Processed output is model-ready, but the pipeline does not fit encoders or
scalers. Great Expectations validates raw and processed datasets before export.
