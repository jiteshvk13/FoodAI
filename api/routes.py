from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException
from pathlib import Path
import shutil
import uuid


from api.request_schema import ImageRequest, ChatRequest
from api.response_schema import APIResponse
from api.dependencies import get_workflow
from api.services import process_image, process_chat

router = APIRouter()

UPLOAD_DIR = Path("artifacts/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_TYPES = {
    "image/jpeg": {".jpg", ".jpeg"},
    "image/png": {".png"},
    "image/webp": {".webp"},
}


@router.post("/image", response_model=APIResponse)
def image(
    image: UploadFile = File(...),
    model_type: str = Form("resnet50"),
    user_choice: str = Form("both"),
    user_id: str = Form(...),
    workflow=Depends(get_workflow),
):
    try:
        if image.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=400,
                detail="Only JPEG, PNG, and WebP images are supported.",
            )

        # Validate file extension
        extension = Path(image.filename or "").suffix.lower()

        if extension not in ALLOWED_TYPES[image.content_type]:
            raise HTTPException(
                status_code=400,
                detail="Image extension does not match its file type.",
            )

        # Create a unique filename
        image_path = UPLOAD_DIR / f"{uuid.uuid4()}{extension}"

        # Save uploaded image
        with image_path.open("wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        # Validate request metadata
        request = ImageRequest(
            model_type=model_type,
            user_choice=user_choice,
            user_id=user_id,
        )

        # Execute LangGraph workflow
        response = process_image(
            image_path=str(image_path),
            request=request,
            workflow=workflow,
        )

        return APIResponse(
            success=True,
            message="Image processed successfully",
            data=response,
        )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to process the uploaded image.",
        )

    finally:
        image.file.close()


@router.post("/chat", response_model=APIResponse)
def chat(
    request: ChatRequest,
    workflow=Depends(get_workflow),
):
    try:
        response = process_chat(
            request=request,
            workflow=workflow,
        )

        return APIResponse(
            success=True,
            message="Chat response generated successfully",
            data=response,
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to process your message.",
        )
