"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from typing import Optional
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..config import get_settings
from ..database.session import init_db
from ..rag.pipeline import RAGPipeline, RAGConfig
from .routes import router, set_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    settings = get_settings()

    # Initialize database
    init_db()

    # Initialize RAG pipeline
    config = RAGConfig(
        top_k=settings.default_top_k,
        use_cache=True,
    )
    pipeline = RAGPipeline(config=config)

    # Load pre-built index if it exists
    index_path = settings.index_dir
    if index_path.exists() and (index_path / "index.faiss").exists():
        print(f"Loading pre-built index from {index_path}...")
        pipeline.retriever.load(index_path)
        print(f"Index loaded successfully! Documents: {pipeline.retriever.vector_store.index.ntotal}")
    else:
        print("WARNING: No pre-built index found. Run 'python index_data.py' first to index data.")

    set_pipeline(pipeline)

    yield

    # Shutdown
    # Cleanup resources if needed
    pass


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application.
    """
    settings = get_settings()

    app = FastAPI(
        title="Multilingual RAG API",
        description="""
        A production-ready Multilingual RAG (Retrieval-Augmented Generation) system.

        ## Features
        - Question answering with context retrieval
        - Multi-turn conversation support
        - Multilingual embeddings and search
        - Response caching
        - Evaluation and benchmarking

        ## Endpoints
        - **POST /qa/ask-question**: Ask a question and get an AI-generated answer
        - **GET /health**: Check system health
        - **POST /evaluate**: Run evaluation metrics
        - **GET /conversations/{id}**: Get conversation history
        """,
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Add request timing middleware
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(process_time)
        return response

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalServerError",
                "message": str(exc),
                "path": str(request.url),
            },
        )

    # Include routers
    app.include_router(router, prefix="/api/v1")

    # Root endpoint
    @app.get("/", tags=["Root"])
    async def root():
        return {
            "message": "Multilingual RAG API",
            "version": "1.0.0",
            "docs": "/docs",
        }

    return app


# Create the application instance
app = create_app()


def run_server():
    """Run the API server."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )


if __name__ == "__main__":
    run_server()
