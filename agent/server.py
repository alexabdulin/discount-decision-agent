"""
HTTP server using aiohttp, listening on port 6789.
Single POST endpoint /evaluate that accepts {"customer_name": "..."}.
"""

import json
import logging

from aiohttp import web

from agent.discount_agent import process_customer

logger = logging.getLogger(__name__)


async def handle_evaluate(request: web.Request) -> web.Response:
    """POST /evaluate — evaluate a customer for discount."""
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return web.json_response(
            {"error": "Invalid JSON in request body"}, status=400
        )

    customer_name = body.get("customer_name")
    if not customer_name or not isinstance(customer_name, str):
        return web.json_response(
            {"error": "Missing or invalid 'customer_name' field"}, status=400
        )

    customer_name = customer_name.strip()
    if not customer_name:
        return web.json_response(
            {"error": "'customer_name' must not be empty"}, status=400
        )

    try:
        result = await process_customer(customer_name)
        return web.json_response(result)
    except Exception as e:
        logger.exception("Error processing customer '%s'", customer_name)
        return web.json_response(
            {"error": f"Internal error: {str(e)}"}, status=500
        )


async def handle_health(request: web.Request) -> web.Response:
    """GET /health — simple health check."""
    return web.json_response({"status": "ok"})


def create_app() -> web.Application:
    """Create and configure the aiohttp application."""
    app = web.Application()
    app.router.add_post("/evaluate", handle_evaluate)
    app.router.add_get("/health", handle_health)
    return app


def run_server(host: str = "0.0.0.0", port: int = 6789) -> None:
    """Start the HTTP server."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Reset any cached DB clients so we always start fresh
    from agent.memory import reset_all
    reset_all()

    app = create_app()
    logger.info("Starting server on %s:%d", host, port)
    web.run_app(app, host=host, port=port)
