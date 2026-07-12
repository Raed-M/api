from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from functools import wraps
from typing import Any

from flask import Flask, jsonify, request, Response
from pydantic import ValidationError as PydanticValidationError

from app.docs import build_docs
from app.errors import APIError, ModelUnavailableError, NotFoundError, PayloadTooLargeError, ValidationError
from app.predictor import ChurnPredictor
from app.schemas import CustomerInput, PredictionRequest, PredictionResponse, HealthResponse, ModelMetadataResponse, ListResponse, Pagination


def create_app() -> Flask:
    app = Flask(__name__)

    predictor = ChurnPredictor()
    predictions: dict[str, dict[str, Any]] = {}

    @app.before_request
    def ensure_request_id() -> None:
        request_id = request.headers.get('X-Request-ID', str(uuid.uuid4()))
        request.environ['request_id'] = request_id

    @app.after_request
    def attach_request_id(response: Response) -> Response:
        response.headers['X-Request-ID'] = request.environ.get('request_id', str(uuid.uuid4()))
        return response

    @app.errorhandler(APIError)
    def handle_api_error(error: APIError):
        return error.to_response()

    @app.errorhandler(PydanticValidationError)
    def handle_pydantic_validation(error: PydanticValidationError):
        details = [
            {'field': '.'.join(str(part) for part in err['loc']), 'message': err['msg']}
            for err in error.errors(include_url=False)
        ]
        return ValidationError('Request validation failed', details).to_response()

    @app.errorhandler(404)
    def handle_not_found(_: Exception):
        return NotFoundError('The requested resource was not found').to_response()

    @app.errorhandler(413)
    def handle_payload_too_large(_: Exception):
        return PayloadTooLargeError('The request body exceeds the maximum size').to_response()

    @app.errorhandler(500)
    def handle_internal_error(error: Exception):
        return APIError('INTERNAL_ERROR', 'An unexpected error occurred', 500).to_response()

    @app.get('/docs')
    def docs():
        return jsonify(build_docs()), 200

    @app.get('/health')
    def health():
        if predictor.model is None or predictor.metadata is None:
            return jsonify({
                'status': 'degraded',
                'model_loaded': False,
                'model_name': None,
                'version': None,
            }), 503

        return jsonify({
            'status': 'ok',
            'model_loaded': True,
            'model_name': predictor.metadata['model_name'],
            'version': predictor.metadata['version'],
        }), 200

    @app.get('/v1/model')
    def model_info():
        if predictor.model is None or predictor.metadata is None:
            raise ModelUnavailableError('Model is not loaded')

        return jsonify({
            'data': predictor.metadata,
        }), 200

    @app.post('/v1/predictions')
    def create_prediction():
        if predictor.model is None or predictor.metadata is None:
            raise ModelUnavailableError('Model is not loaded')

        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            raise ValidationError('Request body must be a JSON object', [{'field': 'body', 'message': 'Expected an object'}])

        customer_payload = payload.get('customer', payload)
        try:
            CustomerInput.model_validate(customer_payload)
        except PydanticValidationError as exc:
            raise ValidationError('Request validation failed', [
                {'field': '.'.join(str(part) for part in err['loc']), 'message': err['msg']}
                for err in exc.errors(include_url=False)
            ]) from exc

        prediction_result = predictor.predict(customer_payload)
        prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
        response_payload = {
            'id': prediction_id,
            'churn_probability': prediction_result['churn_probability'],
            'label': prediction_result['label'],
            'threshold': prediction_result['threshold'],
            'model_version': prediction_result['model_version'],
            'created_at': datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z'),
        }
        predictions[prediction_id] = response_payload
        response = jsonify({'data': response_payload})
        response.status_code = 201
        response.headers['Location'] = f"/v1/predictions/{prediction_id}"
        return response

    @app.post('/v1/predictions:batch')
    def batch_predictions():
        if predictor.model is None or predictor.metadata is None:
            raise ModelUnavailableError('Model is not loaded')

        payload = request.get_json(silent=True) or []
        if not isinstance(payload, list):
            raise ValidationError('Request body must be a JSON array', [{'field': 'body', 'message': 'Expected an array'}])
        if len(payload) > 100:
            raise PayloadTooLargeError('Batch size cannot exceed 100 customers')

        results = []
        for item in payload:
            if not isinstance(item, dict):
                raise ValidationError('Each batch item must be an object', [{'field': 'items', 'message': 'Expected an object'}])
            customer_payload = item.get('customer', item)
            prediction_result = predictor.predict(customer_payload)
            prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
            response_payload = {
                'id': prediction_id,
                'churn_probability': prediction_result['churn_probability'],
                'label': prediction_result['label'],
                'threshold': prediction_result['threshold'],
                'model_version': prediction_result['model_version'],
                'created_at': datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z'),
            }
            predictions[prediction_id] = response_payload
            results.append(response_payload)

        return jsonify({'data': results}), 200

    @app.get('/v1/predictions/<prediction_id>')
    def get_prediction(prediction_id: str):
        prediction = predictions.get(prediction_id)
        if prediction is None:
            raise NotFoundError(f'Prediction {prediction_id} was not found')
        return jsonify({'data': prediction}), 200

    @app.get('/v1/predictions')
    def list_predictions():
        limit = request.args.get('limit', default=20, type=int)
        offset = request.args.get('offset', default=0, type=int)
        label = request.args.get('label', default=None, type=str)
        if limit < 1:
            raise ValidationError('limit must be at least 1', [{'field': 'limit', 'message': 'Value must be >= 1'}])
        if offset < 0:
            raise ValidationError('offset must be at least 0', [{'field': 'offset', 'message': 'Value must be >= 0'}])

        filtered = list(predictions.values())
        if label:
            filtered = [item for item in filtered if item['label'] == label]

        total = len(filtered)
        page = filtered[offset:offset + limit]
        response_payload = {
            'data': page,
            'pagination': {'limit': limit, 'offset': offset, 'total': total},
        }
        return jsonify(response_payload), 200

    @app.delete('/v1/predictions/<prediction_id>')
    def delete_prediction(prediction_id: str):
        predictions.pop(prediction_id, None)
        return '', 204

    @app.before_request
    def load_model_on_startup() -> None:
        if not hasattr(app, '_model_loaded'):
            try:
                predictor.load()
                app._model_loaded = True
            except Exception as exc:
                app._model_loaded = False
                app._load_error = str(exc)

    return app


app = create_app()
