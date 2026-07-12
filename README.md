# Churn Prediction API

This Flask service loads the trained churn model from the artifacts directory and exposes a small REST API for scoring customers.

## Run

```bash
python app/main.py
```

## Endpoints

- GET /health
- GET /v1/model
- POST /v1/predictions
- POST /v1/predictions:batch
- GET /v1/predictions/{id}
- GET /v1/predictions
- DELETE /v1/predictions/{id}

## Example request

```json
{
  "customer": {
    "tenure_months": 2,
    "monthly_charges": 95.5,
    "total_charges": 191.0,
    "support_tickets": 4,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "has_streaming": false
  }
}
```

## 5 API design decisions I made and why

1. POST /v1/predictions returns 201 Created: This is because the model is used to predict, and a new prediction object is created as a result.
2. Predictions are considered resources: because they are
  - Stored in memory,
  - Have their own unique IDs (addressable)
  - Retrievable after creation.
3. Validation errors return 422: Since the payload of the requests are syntactically correct, but symantically incorrect.
4. The model is loaded once at app startup so each request avoids repeated disk I/O and the service can fail fast when artifacts are missing.
5. The API uses a consistent error envelope so clients can reliably handle failures without inspecting ad hoc payloads.
