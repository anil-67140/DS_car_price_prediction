# Model selection

Nine models and a baseline were compared with 5-fold cross-validation on the training data. The test set was not used for the choice.

```mermaid
flowchart TD
    A[Training data] --> B[Cross-validate<br/>9 models and a baseline]
    B --> C[Tune the best single model<br/>with random search]
    C --> D{Which has the<br/>lowest CV error?}
    B --> D
    D --> E[Ensemble<br/>XGBoost and Random Forest]
    E --> F[Evaluate once on test data]
```

The ensemble's cross-validation error is 2.27 lakh. XGBoost is about 4% worse at under 2% of the file size.

[Back to README](../README.md)
