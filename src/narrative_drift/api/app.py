"""The FastAPI application."""

from collections.abc import Sequence

import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from narrative_drift import __version__
from narrative_drift.api.routes import router


def create_app(engine: sa.Engine, cors_origins: Sequence[str] = ()) -> FastAPI:
    """The API over `engine`, which the caller disposes.

    Browsers may call it from `cors_origins` (`*` for any origin); without any, no CORS headers
    are sent.
    """
    app = FastAPI(
        title="narrative-drift",
        version=__version__,
        description=(
            "Read-only access to the topics, shift signals, interpretations and cost ledger "
            "of a narrative-drift database."
        ),
    )
    app.state.engine = engine
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["GET"],
            allow_headers=["*"],
        )
    app.include_router(router)
    return app
