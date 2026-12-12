# 2026-12-11 - 修改 - R3 推理失败返回 HTTP 500 + 完整堆栈；空消息异常用类型名
# 安装时复制到 X-AnyLabeling-Server/app/api/predict.py
import base64
import cv2
import numpy as np
from loguru import logger

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse

from app.schemas.request import PredictRequest
from app.schemas.response import (
    ErrorDetail,
    ErrorResponse,
    PredictResponse,
    SuccessResponse,
)

router = APIRouter()


def _exc_message(exc: BaseException) -> str:
    """AssertionError 等 str(e) 为空时退回类型名，避免日志/响应冒号后空白"""
    text = str(exc).strip()
    if text:
        return text
    return repr(exc) or type(exc).__name__


def _error_payload(code: str, message: str) -> dict:
    """ErrorResponse 序列化为 dict（兼容 pydantic v1/v2）"""
    body = ErrorResponse(error=ErrorDetail(code=code, message=message))
    if hasattr(body, "model_dump"):
        return body.model_dump()
    return body.dict()


@router.post("/v1/predict")
async def predict(request: PredictRequest):
    """Execute prediction on an image.

    Args:
        request: Prediction request with model, image, and parameters.

    Returns:
        Success response with prediction results or error response.
    """
    from app.main import loader, inference_executor

    try:
        _ = loader.get_model(request.model)
    except ValueError as e:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=_error_payload("MODEL_NOT_FOUND", str(e)),
        )

    try:
        image_data = (
            request.image.split(",")[1]
            if "," in request.image
            else request.image
        )
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=_error_payload(
                    "INVALID_IMAGE", "Failed to decode image"
                ),
            )
    except Exception as e:
        logger.exception("Image decoding error: {}", _exc_message(e))
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=_error_payload(
                "INVALID_IMAGE",
                f"Failed to decode image: {_exc_message(e)}",
            ),
        )

    try:
        result = await inference_executor.execute(
            request.model, image, request.params
        )
        return SuccessResponse(data=PredictResponse(**result))
    except RuntimeError as e:
        if "queue is full" in str(e).lower():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Task queue is full, please try again later",
            )
        logger.exception("Inference error: {}", _exc_message(e))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload("INFERENCE_ERROR", _exc_message(e)),
        )
    except Exception as e:
        logger.exception("Inference error: {}", _exc_message(e))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload("INFERENCE_ERROR", _exc_message(e)),
        )
