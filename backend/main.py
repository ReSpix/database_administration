import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator

from backend.api import clients, couriers, public, restaurants, private, recommendations
from backend.courier_locations import redis_client
from backend.database.session import engine, async_session_factory
from backend.database.models import Base
from backend.recommendations.qdrant import init_qdrant
from backend.recommendations.flavorgraph import get_encoder

logger = logging.getLogger(__name__)

http_requests_received = Counter(
    "http_requests_received_total",
    "Total number of HTTP requests received by the application",
)


async def init_seed_data() -> None:
    """Initialize database with seed data if empty."""
    from sqlalchemy import select
    from backend.database.models import (
        AuthProvider,
        Brand,
        Client,
        Courier,
        Dish,
        MenuItem,
        OrderStatus,
        Restaurant,
    )
    from decimal import Decimal

    async with async_session_factory() as session:
        # Check if already initialized
        existing_brand = await session.scalar(select(Brand).limit(1))
        if existing_brand:
            return

        print("Initializing database with seed data...")

        # Create order statuses
        statuses = ["new", "accepted", "ready", "assigned", "picked_up", "delivered"]
        session.add_all([OrderStatus(name=name) for name in statuses])
        await session.flush()

        # Create brand
        brand = Brand(name="Test Brand", description="Test brand for simulation")
        session.add(brand)
        await session.flush()

        # Create dishes
        dishes_data = [
            "Margherita", "Pepperoni", "Vegetarian", "Four Cheese",
            "Ribeye Steak", "Filet Mignon", "Burger", "Salmon Roll",
            "Tuna Sashimi", "California Roll", "Eel Roll",
        ]

        session.add_all([
            Dish(
                id=dish_id,
                brand_id=brand.id,
                name=name,
                description=f"{name} for stress testing",
            )
            for dish_id, name in enumerate(dishes_data, start=1)
        ])
        await session.flush()

        session.add_all([
            Restaurant(
                id=restaurant_id,
                brand_id=brand.id,
                address=f"Test restaurant {restaurant_id}",
                longitude=Decimal("37.6173") + Decimal(restaurant_id) * Decimal("0.0001"),
                latitude=Decimal("55.7558") + Decimal(restaurant_id) * Decimal("0.0001"),
            )
            for restaurant_id in range(1, 101)
        ])
        await session.flush()

        session.add_all([
            MenuItem(
                id=(restaurant_id - 1) * len(dishes_data) + dish_id,
                restaurant_id=restaurant_id,
                dish_id=dish_id,
                price=Decimal(10 + dish_id),
            )
            for restaurant_id in range(1, 101)
            for dish_id in range(1, len(dishes_data) + 1)
        ])

        # Create auth provider
        auth_provider = AuthProvider(name="test")
        session.add(auth_provider)
        await session.flush()

        session.add_all([
            Client(
                id=client_id,
                auth_provider_id=auth_provider.id,
                external_id=f"client_{client_id}",
            )
            for client_id in range(1, 1001)
        ])
        session.add_all([
            Courier(id=courier_id, name=f"Courier {courier_id}")
            for courier_id in range(1, 501)
        ])

        await session.commit()
        print("Database seed data initialized successfully!")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Create tables if they don't exist
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    # Initialize seed data
    await init_seed_data()

    await asyncio.to_thread(get_encoder)
    await asyncio.to_thread(init_qdrant)
    logger.info("FlavorGraph weights and Qdrant collection ready")

    try:
        yield
    finally:
        try:
            await redis_client.aclose()
        finally:
            await engine.dispose()



app = FastAPI(title="Food Delivery API", lifespan=lifespan)


@app.middleware("http")
async def count_received_requests(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    http_requests_received.inc()
    return await call_next(request)


Instrumentator(
    excluded_handlers=["^/metrics$"],
    should_instrument_requests_inprogress=True,
).instrument(app)

app.include_router(public.router)
app.include_router(clients.router)
app.include_router(restaurants.router)
app.include_router(couriers.router)
app.include_router(private.router)
app.include_router(recommendations.router)

@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/db")
async def db_health_check() -> dict[str, str]:
    from sqlalchemy import text
    from fastapi import HTTPException
    # 1. Сырой коннект
    try:
        async with engine.connect() as conn:
            row = (await conn.execute(
                text("select current_user, current_database(), version()")
            )).one()
    except Exception as e:                                  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"connection: FAIL {type(e).__name__}: {e}",
        ) from e

    # 2. Сессия из фабрики — то, что реально отдают эндпоинты
    try:
        async with async_session_factory() as s:
            val = await s.scalar(text("select 1"))
    except Exception as e:                                  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"session: FAIL {type(e).__name__}: {e}",
        ) from e

    server_line = row[2].splitlines()[0]
    return {
        "connection": f"OK   user={row[0]}  db={row[1]}",
        "server": server_line,
        "session": f"OK   select 1 -> {val}",
    }

