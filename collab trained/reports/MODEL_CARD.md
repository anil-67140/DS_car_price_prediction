# Used-Car Price Prediction (Pakistan)

**Model:** Ensemble
**Data:** multabench/extended-text-reg-used-car-pakistan (71,148 rows after cleaning; prices from 2021)

## Test results
| Metric | Baseline | Model |
|---|---|---|
| MAE (PKR) | 1,553,698 | 217,373 |
| R2 | -0.049 | 0.947 |
| Median % error | 47.1 | 5.2 |
| Within 20% | 18.9% | 91.2% |

80% price range, measured coverage: 81.0%

## Limitations
- Prices reflect 2021. They are not today's market prices.
- Targets are listing data, so they may differ from final sale prices.
- No information on condition, accidents, colour or fuel type.
- Rare brands and very expensive cars are less reliable (see error-by-segment charts).

## Next improvements
Newer data, inflation or time adjustment, condition features, drift monitoring, API and web app.
