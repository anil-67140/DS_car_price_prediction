# Architecture

The dashboard and the API load the same saved model bundle.

```mermaid
flowchart LR
    U([User]) --> ST[Streamlit dashboard]
    C([API client]) --> API[FastAPI]
    ST --> S[service.py]
    API --> S
    S --> M[(Model bundle<br/>car_price_model.pkl.gz)]
    ST --> R[(Data, reports<br/>and figures)]
    NB[Colab notebook] --> M
    NB --> R
```

The bundle holds the model, the feature code, the `predict` function, the price range values and training details.

[Back to README](../README.md)
