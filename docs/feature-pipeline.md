# Feature pipeline

All preprocessing sits inside one scikit-learn pipeline, so it is learned from training data only.

```mermaid
flowchart TD
    I[Car details] --> FB[Feature builder<br/>age, km per year, variant names]
    FB --> N[Numeric<br/>median fill and scale]
    FB --> L[Transmission and assembly<br/>one-hot]
    FB --> H[Make, model, city<br/>target encoding]
    FB --> T[Version text<br/>TF-IDF]
    N --> M[Regression model<br/>predicts log price]
    L --> M
    H --> M
    T --> M
    M --> P([Price in PKR])
```

[Back to README](../README.md)
