"""The FastAPI application."""

from collections.abc import Sequence
from pathlib import Path, PurePath

import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.types import Scope

from narrative_drift import __version__
from narrative_drift.api.routes import router

UI_PATH = "/ui"


class _SinglePageApp(StaticFiles):
    """The built UI. A path without a file extension is a route of the UI and gets its
    `index.html`; a missing asset stays a 404."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404 or PurePath(path).suffix:
                raise
            return await super().get_response("index.html", scope)


def create_app(
    engine: sa.Engine, cors_origins: Sequence[str] = (), ui_dir: Path | None = None
) -> FastAPI:
    """The API over `engine`, which the caller disposes.

    Browsers may call it from `cors_origins` (`*` for any origin); without any, no CORS headers
    are sent. With `ui_dir`, the directory of a UI build, the UI is served at `/ui/` and `/`
    redirects there.
    """
    app = FastAPI(
        title="narrative-drift",
        version=__version__,
        description=(
            "Read-only access to the topics, shift signals, interpretations and cost ledger "
            "of a narrative-drift database, and the definitions of user topics."
        ),
    )
    app.state.engine = engine
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["*"],
        )
    app.include_router(router)
    if ui_dir is not None:
        app.mount(UI_PATH, _SinglePageApp(directory=ui_dir, html=True), name="ui")

        @app.get("/", include_in_schema=False)
        def redirect_to_ui() -> RedirectResponse:
            return RedirectResponse(f"{UI_PATH}/")

    return app
