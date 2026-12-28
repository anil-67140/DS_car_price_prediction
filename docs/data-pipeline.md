# Data pipeline

72,655 raw listings become 71,148 after cleaning.

```mermaid
flowchart TD
    A[Hugging Face dataset<br/>72,655 rows] --> B[Fix wrongly split names]
    B --> C[Remove 1,507 exact duplicates]
    C --> D[Check price and model year]
    D --> E[Blank impossible engine size<br/>and suspicious mileage]
    E --> F[Split by price band]
    F --> TR[Train: 56,918 cars]
    F --> TE[Test: 14,230 cars]
    TR --> EDA[Exploratory analysis]
```

A row is removed only when it cannot be used. A single bad value is blanked and filled in later.

[Back to README](../README.md)
