import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as client:
        yield client


def test_health(client):
    response = client.get('/health')
    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'ok'


def test_model_info(client):
    response = client.get('/v1/model')
    assert response.status_code == 200
    data = response.get_json()
    assert 'model_name' in data['data']
    assert 'version' in data['data']


def test_single_prediction(client):
    payload = {
        'tenure_months': 2,
        'monthly_charges': 95.5,
        'total_charges': 191.0,
        'support_tickets': 4,
        'contract_type': 'month-to-month',
        'internet_service': 'fiber',
        'has_streaming': False,
    }
    response = client.post('/v1/predictions', json=payload)
    assert response.status_code == 201
    body = response.get_json()
    assert body['data']['label'] in {'retained', 'churned'}
    assert body['data']['churn_probability'] >= 0
    assert response.headers['Location']


def test_validation_error(client):
    payload = {
        'tenure_months': 2,
        'monthly_charges': 95.5,
        'total_charges': 191.0,
        'support_tickets': 4,
        'contract_type': 'unknown',
        'internet_service': 'fiber',
        'has_streaming': False,
    }
    response = client.post('/v1/predictions', json=payload)
    assert response.status_code == 422
    body = response.get_json()
    assert body['error']['code'] == 'VALIDATION_ERROR'
