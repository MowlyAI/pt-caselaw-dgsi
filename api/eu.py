"""The same API under /eu, for requests whose data has to be processed in the EU.

Answering a search asks AI models about the question, and a question can say something
about a client. Under /eu those requests go to OpenRouter's European address, which only
runs models in Europe, with a key of its own (OPENROUTER_EU_API_KEY). Nothing is asked
elsewhere: without that key the search uses keywords alone. Every other address answers
as it always did.
"""
from __future__ import annotations

from contextvars import ContextVar

from fastapi import FastAPI
from starlette.routing import Route, Router
from starlette.types import ASGIApp, Receive, Scope, Send

_in_eu: ContextVar[bool] = ContextVar("in_eu", default=False)


def in_eu() -> bool:
    """Whether the request being answered came through /eu."""
    return _in_eu.get()


class EuAddress:
    """Routes of the API, with in_eu() true while one of them answers."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        token = _in_eu.set(True)
        try:
            await self.app(scope, receive, send)
        finally:
            _in_eu.reset(token)


def add_eu_address(app: FastAPI) -> None:
    """Every endpoint of the app also answers under /eu. Called after the last one: it
    shadows none.

    The pages that describe the API don't: asked for there, some versions of FastAPI would
    add /eu to the description of every address.
    """
    app.mount("/eu", EuAddress(Router([r for r in app.routes if type(r) is not Route])))
