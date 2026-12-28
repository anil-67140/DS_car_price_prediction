# Prediction flow

Each estimate comes with an 80% price range.

```mermaid
sequenceDiagram
    actor Client
    participant API as FastAPI
    participant S as service.py
    participant B as Model bundle
    Client->>API: POST /predict
    API->>API: Validate fields
    API->>S: Car details
    S->>B: Load once, then predict
    B->>B: Predict price and add range
    B->>B: Warn if make or model is unknown
    B-->>S: Estimate, low, high, warnings
    S-->>API: Result
    API-->>Client: JSON response
```

## How the range is built

```mermaid
flowchart LR
    A[Predict each training car<br/>with a model that did not see it] --> B[Measure errors<br/>on the log scale]
    B --> C[Take the 10th and<br/>90th percentiles]
    C --> D[Apply them to<br/>new predictions]
```

On the test set, 81.0% of listed prices fell inside the range.

[Back to README](../README.md)
