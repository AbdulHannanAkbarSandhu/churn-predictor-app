# Customer churn model card

## Intended use

This Random Forest model is a demonstration for prioritising telecom retention outreach. It is not a fully validated customer-impact or credit decisioning system.

## Evaluation

The checked-in model can be evaluated reproducibly at any decision threshold:

```bash
python evaluate_model.py --threshold 0.60 --output metrics.json
```

The report includes ROC AUC, precision, recall, F1, sample count, and the selected threshold. The threshold changes the precision/recall trade-off; it should be selected against a documented business cost matrix rather than accuracy alone.

## Data and limitations

- Training data: IBM Telco Customer Churn sample data committed in this repository.
- The serialized artifact is evaluated with scikit-learn 1.6.1; keep that version aligned when loading `churn_model.pkl`.
- The model may reflect historical sampling and encoding artefacts in that dataset.
- Validate calibration, drift, subgroup performance, and intervention outcomes before production use.
- Do not use the output as the sole basis for decisions that materially affect a customer.
