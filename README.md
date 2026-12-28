# 🚗 Used-Car Price Prediction (Pakistan)

![CI](https://github.com/anil-67140/DS_car_price_prediction/actions/workflows/ci.yml/badge.svg)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)

End-to-end regression project: data cleaning, EDA, model comparison, tuning, a price range, a dashboard and a REST API.

Prices are **2021 listing prices**, not today's market.

## Documentation

| Page | What it covers |
|---|---|
| [Architecture](docs/architecture.md) | Components and how they connect |
| [Data pipeline](docs/data-pipeline.md) | Audit, cleaning and splitting |
| [Feature pipeline](docs/feature-pipeline.md) | Features and preprocessing |
| [Model selection](docs/model-selection.md) | Comparison, tuning and final choice |
| [Prediction flow](docs/prediction-flow.md) | Price estimate and price range |
| [Model results](docs/model-results.md) | Diagnostics and error analysis |

## Results (14,230 unseen cars)
| Metric | Median-price baseline | Ensemble (XGBoost + Random Forest) |
|---|---|---|
| MAE | 15.54 lakh | **2.17 lakh** |
| R² | -0.05 | **0.947** |
| Median % error | 47.1% | **5.2%** |
| Within ±20% | 18.9% | **91.2%** |

The 80% price range contained the listed price for 81.0% of test cars.

## Model comparison (5-fold CV on 56,918 cars)
| Model | CV MAE (lakh) | Saved size (MB) |
|---|---|---|
| Ensemble | 2.27 | 66.8 |
| Extra Trees | 2.29 | 91.1 |
| Random Forest | 2.32 | 65.4 |
| XGBoost | 2.36 | 1.1 |
| Neural Network | 2.73 | 0.7 |
| KNN | 2.83 | 4.7 |
| Decision Tree | 2.86 | 0.2 |
| Ridge | 3.57 | 0.04 |
| Lasso | 3.89 | 0.04 |
| Baseline | 15.79 | 0.04 |

**Trade-off:** the Ensemble has the lowest error, but XGBoost is only about 4% behind at under 2% of the size.

![Diagnostics](collab%20trained/figures/11_diagnostics.png)
![Feature importance](collab%20trained/figures/13_permutation_importance.png)

## Run it (Python 3.13)

**First get the model.** The file (about 67 MB) is not stored in git. Run `notebooks/Car_Price_Prediction_Pakistan_Colab.ipynb` in Google Colab, then copy `car_price_project/models/car_price_model.pkl.gz` from your Google Drive into `collab trained/models/`.

```bash
git clone https://github.com/anil-67140/DS_car_price_prediction.git
cd DS_car_price_prediction
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app/dashboard.py           # dashboard: http://localhost:8501
uvicorn api.main:app --reload            # API, docs at http://localhost:8000/docs
pytest -q                                # tests
```

The API tests are skipped when the model file is missing, as it is in CI. There, CI only checks the code style.

Example request:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"make":"Toyota","model":"Corolla","version":"GLi 1.3 VVTi","make_year":2017,"cc":1300,"mileage":55000,"assembly":"Local","transmission":"Manual","registered_city":"Lahore"}'
```

Docker: `docker build -t car-price . && docker run -p 8501:8501 car-price`

## Folder structure
```
├── app/dashboard.py      Streamlit dashboard
├── api/main.py           FastAPI service with input validation
├── docs/                 diagrams and results
├── src/service.py        model loading and prediction
├── tests/                API tests
├── notebooks/            training notebook (Colab)
├── collab trained/       data, figures, reports, local models
├── .github/workflows/    CI: lint and tests
├── Dockerfile
└── requirements*.txt
```

## Workflow
1. Download the [dataset](https://huggingface.co/datasets/multabench/extended-text-reg-used-car-pakistan) in code.
2. Audit and clean (split names, duplicates, implausible values).
3. Split 80/20, then explore the training data.
4. Build features inside a scikit-learn pipeline to limit leakage.
5. Compare models with cross-validation, tune, then evaluate once on the test set.

## Limitations
- Prices are from 2021 and are listing prices, not confirmed sale prices.
- No information on condition or accident history.
- Some of the largest errors are cheap listings priced far below similar cars, possibly data-entry errors.
- The model file only loads with the pinned versions. Load only model files you trust.
