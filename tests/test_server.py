"""
Tests for the HTTP server endpoints.
"""

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestClient, TestServer

from agent.server import create_app


@pytest.fixture
def app():
    """Create test application."""
    return create_app()


@pytest.fixture
async def client(app, aiohttp_client):
    """Create test client."""
    return await aiohttp_client(app)


class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self, client):
        resp = await client.get("/health")
        assert resp.status == 200
        data = await resp.json()
        assert data["status"] == "ok"


class TestEvaluateEndpoint:
    @pytest.mark.asyncio
    async def test_missing_body(self, client):
        resp = await client.post(
            "/evaluate",
            data="not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status == 400

    @pytest.mark.asyncio
    async def test_missing_customer_name(self, client):
        resp = await client.post("/evaluate", json={})
        assert resp.status == 400
        data = await resp.json()
        assert "error" in data

    @pytest.mark.asyncio
    async def test_empty_customer_name(self, client):
        resp = await client.post("/evaluate", json={"customer_name": "  "})
        assert resp.status == 400

    @pytest.mark.asyncio
    async def test_invalid_customer_name_type(self, client):
        resp = await client.post("/evaluate", json={"customer_name": 123})
        assert resp.status == 400
