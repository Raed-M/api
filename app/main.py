from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError as PydanticValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.errors import APIError, ModelUnavailableError, NotFoundError, PayloadTooLargeError, ValidationError
from app.predictor import ChurnPredictor
from app.schemas import (
    BatchPredictionEnvelope,
    ErrorEnvelope,
    HealthResponse,
    ListResponse,
    ModelMetadataEnvelope,
    PredictionEnvelope,
    PredictionRequest,
    RootResponse,
)


def create_app() -> FastAPI:
    predictor = ChurnPredictor()
    predictions: dict[str, dict[str, Any]] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            predictor.load()
        except Exception as exc:
            app.state.load_error = str(exc)
        yield

    app = FastAPI(title='Churn Prediction API', lifespan=lifespan)

    @app.middleware('http')
    async def attach_request_id(request: Request, call_next):
        request_id = request.headers.get('X-Request-ID', str(uuid.uuid4()))
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers['X-Request-ID'] = request_id
        return response

    @app.exception_handler(APIError)
    async def handle_api_error(_: Request, error: APIError):
        return JSONResponse(
            status_code=error.status_code,
            content={'error': {'code': error.code, 'message': error.message, 'details': error.details}},
        )

    @app.exception_handler(PydanticValidationError)
    async def handle_pydantic_validation(_: Request, error: PydanticValidationError):
        details = [
            {'field': '.'.join(str(part) for part in err['loc']), 'message': err['msg']}
            for err in error.errors(include_url=False)
        ]
        return JSONResponse(
            status_code=422,
            content={'error': {'code': 'VALIDATION_ERROR', 'message': 'Request validation failed', 'details': details}},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(_: Request, error: RequestValidationError):
        details = [
            {'field': '.'.join(str(part) for part in err['loc'] if part != 'body'), 'message': err['msg']}
            for err in error.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={'error': {'code': 'VALIDATION_ERROR', 'message': 'Request validation failed', 'details': details}},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(_: Request, error: StarletteHTTPException):
        if error.status_code == 404:
            return JSONResponse(
                status_code=404,
                content={'error': {'code': 'NOT_FOUND', 'message': 'The requested resource was not found', 'details': []}},
            )
        if error.status_code == 413:
            return JSONResponse(
                status_code=413,
                content={'error': {'code': 'PAYLOAD_TOO_LARGE', 'message': 'The request body exceeds the maximum size', 'details': []}},
            )
        return JSONResponse(
            status_code=error.status_code,
            content={'error': {'code': 'HTTP_ERROR', 'message': str(error.detail), 'details': []}},
        )

    @app.exception_handler(Exception)
    async def handle_internal_error(_: Request, __: Exception):
        return JSONResponse(
            status_code=500,
            content={'error': {'code': 'INTERNAL_ERROR', 'message': 'An unexpected error occurred', 'details': []}},
        )

    @app.get('/', response_model=RootResponse, summary='API welcome message')
    async def root():
        return {'message': 'Welcome to the Churn Prediction API. Use /docs for API documentation.'}

    @app.get(
        '/health',
        response_model=HealthResponse,
        summary='Check API and model health',
        responses={503: {'model': HealthResponse, 'description': 'Model failed to load'}},
    )
    async def health():
        if predictor.model is None or predictor.metadata is None:
            return JSONResponse(status_code=503, content={
                'status': 'degraded',
                'model_loaded': False,
                'model_name': None,
                'version': None,
            })

        return {
            'status': 'ok',
            'model_loaded': True,
            'model_name': predictor.metadata['model_name'],
            'version': predictor.metadata['version'],
        }

    @app.get(
        '/v1/model',
        response_model=ModelMetadataEnvelope,
        summary='Get metadata about the loaded model',
        responses={503: {'model': ErrorEnvelope, 'description': 'Model is not loaded'}},
    )
    async def model_info():
        if predictor.model is None or predictor.metadata is None:
            raise ModelUnavailableError('Model is not loaded')

        return {'data': predictor.metadata}

    @app.post(
        '/v1/predictions',
        status_code=201,
        response_model=PredictionEnvelope,
        summary='Create a churn prediction for a single customer',
        responses={
            422: {'model': ErrorEnvelope, 'description': 'Request validation failed'},
            503: {'model': ErrorEnvelope, 'description': 'Model is not loaded'},
        },
    )
    async def create_prediction(body: PredictionRequest):
        if predictor.model is None or predictor.metadata is None:
            raise ModelUnavailableError('Model is not loaded')

        customer_payload = body.customer.model_dump()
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
        return JSONResponse(
            status_code=201,
            content={'data': response_payload},
            headers={'Location': f"/v1/predictions/{prediction_id}"},
        )

    @app.post(
        '/v1/predictions:batch',
        response_model=BatchPredictionEnvelope,
        summary='Create churn predictions for a batch of up to 100 customers',
        responses={
            413: {'model': ErrorEnvelope, 'description': 'Batch size exceeds 100 customers'},
            422: {'model': ErrorEnvelope, 'description': 'Request validation failed'},
            503: {'model': ErrorEnvelope, 'description': 'Model is not loaded'},
        },
    )
    async def batch_predictions(body: list[PredictionRequest]):
        if predictor.model is None or predictor.metadata is None:
            raise ModelUnavailableError('Model is not loaded')

        if len(body) > 100:
            raise PayloadTooLargeError('Batch size cannot exceed 100 customers')

        results = []
        for item in body:
            customer_payload = item.customer.model_dump()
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

        return {'data': results}

    @app.get(
        '/v1/predictions/{prediction_id}',
        response_model=PredictionEnvelope,
        summary='Retrieve a previously created prediction by id',
        responses={404: {'model': ErrorEnvelope, 'description': 'Prediction was not found'}},
    )
    async def get_prediction(
        prediction_id: str = Path(..., description='Identifier of the prediction to retrieve.', examples=['pred_40b33f1c16ca']),
    ):
        prediction = predictions.get(prediction_id)
        if prediction is None:
            raise NotFoundError(f'Prediction {prediction_id} was not found')
        return {'data': prediction}

    @app.get(
        '/v1/predictions',
        response_model=ListResponse,
        summary='List predictions with optional pagination and label filtering',
        responses={422: {'model': ErrorEnvelope, 'description': 'Invalid limit or offset'}},
    )
    async def list_predictions(
        limit: int = Query(20, description='Maximum number of predictions to return.', examples=[10]),
        offset: int = Query(0, description='Number of predictions to skip before collecting results.', examples=[0]),
        label: str | None = Query(None, description="Filter results to a single label, e.g. 'churned' or 'retained'.", examples=['churned']),
    ):
        if limit < 1:
            raise ValidationError('limit must be at least 1', [{'field': 'limit', 'message': 'Value must be >= 1'}])
        if offset < 0:
            raise ValidationError('offset must be at least 0', [{'field': 'offset', 'message': 'Value must be >= 0'}])

        filtered = list(predictions.values())
        if label:
            filtered = [item for item in filtered if item['label'] == label]

        total = len(filtered)
        page = filtered[offset:offset + limit]
        return {
            'data': page,
            'pagination': {'limit': limit, 'offset': offset, 'total': total},
        }

    @app.delete(
        '/v1/predictions/{prediction_id}',
        status_code=204,
        summary='Delete a prediction by id',
    )
    async def delete_prediction(
        prediction_id: str = Path(..., description='Identifier of the prediction to delete.', examples=['pred_40b33f1c16ca']),
    ):
        predictions.pop(prediction_id, None)
        return None

    return app


app = create_app()
