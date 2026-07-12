from __future__ import annotations

from typing import Any

from flask import jsonify


class APIError(Exception):
    def __init__(self, code: str, message: str, status_code: int, details: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or []

    def to_response(self):
        return jsonify({
            'error': {
                'code': self.code,
                'message': self.message,
                'details': self.details,
            }
        }), self.status_code


class ValidationError(APIError):
    def __init__(self, message: str, details: list[dict[str, Any]] | None = None):
        super().__init__('VALIDATION_ERROR', message, 422, details)


class NotFoundError(APIError):
    def __init__(self, message: str):
        super().__init__('NOT_FOUND', message, 404)


class PayloadTooLargeError(APIError):
    def __init__(self, message: str):
        super().__init__('PAYLOAD_TOO_LARGE', message, 413)


class ModelUnavailableError(APIError):
    def __init__(self, message: str):
        super().__init__('MODEL_UNAVAILABLE', message, 503)
