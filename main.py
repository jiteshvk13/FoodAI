from contextlib import asynccontextmanager
from llm.workflow import preload_models
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from api.routes import router
from src.model_registry import ModelRegistry
from src.logger import get_logger

logger = get_logger(__name__)

model_registry = ModelRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Loading FoodAI models...")

    model_registry.get_model("cnn")
    model_registry.get_model("resnet50")

    logger.info("Both FoodAI models loaded successfully")

    yield

    logger.info("FoodAI application shutting down")


app = FastAPI(
    title="FoodAI",
    description="AI-powered food recognition and recipe assistant",
    version="1.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory="templates")

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


app.include_router(router, prefix="/api/v1")
