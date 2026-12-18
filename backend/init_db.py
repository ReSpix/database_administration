#!/usr/bin/env python3
"""Initialize database with test data for simulation."""

import os
import asyncio
from decimal import Decimal

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.models import (
    AuthProvider,
    Base,
    Brand,
    Client,
    Courier,
    Dish,
    MenuItem,
    OrderStatus,
    Restaurant,
)
from backend.database.session import async_session_factory, engine

SCHEMA_ONLY = os.getenv("INIT_DB_SCHEMA_ONLY") == "1"
FORCE_SEED = os.getenv("INIT_DB_FORCE_SEED") == "1"

async def init_db() -> None:
    # Create all tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if FORCE_SEED:
            await conn.execute(text("""
                TRUNCATE TABLE
                    order_assignments, order_items, orders,
                    clients, couriers, restaurants, menu_items,
                    dishes, brands, auth_providers, order_statuses
                RESTART IDENTITY CASCADE;
            """))

    if SCHEMA_ONLY:
        return
    
    async with async_session_factory() as session:
        # Check if already initialized
        existing_brand = await session.scalar(select(Brand).limit(1))
        if existing_brand:
            print("Database already initialized, skipping...")
            return

        print("Initializing database...")

        # Create order statuses
        statuses = ["new", "accepted", "ready", "assigned", "picked_up", "delivered"]
        session.add_all([OrderStatus(name=name) for name in statuses])

        # Create brand
        brand = Brand(name="Test Brand", description="Test brand for simulation")
        session.add(brand)
        await session.flush()

        # Create dishes
        dishes_data = [
            ("Margherita", "Classic pizza"),
            ("Pepperoni", "Spicy pizza"),
            ("Vegetarian", "Veggie pizza"),
            ("Four Cheese", "Cheese pizza"),
            ("Ribeye Steak", "Premium steak"),
            ("Filet Mignon", "Tender steak"),
            ("Burger", "Beef burger"),
            ("Salmon Roll", "Sushi roll"),
            ("Tuna Sashimi", "Fresh tuna"),
            ("California Roll", "Classic roll"),
            ("Eel Roll", "Unagi roll"),
        ]
        
        dishes = [
            Dish(id=dish_id, brand_id=brand.id, name=name, description=desc)
            for dish_id, (name, desc) in enumerate(dishes_data, start=1)
        ]
        session.add_all(dishes)

        # Create a large, reproducible test catalog.
        restaurants = [
            Restaurant(
                id=restaurant_id,
                brand_id=brand.id,
                address=f"Test restaurant {restaurant_id}",
                longitude=Decimal("37.6173") + Decimal(restaurant_id) * Decimal("0.0001"),
                latitude=Decimal("55.7558") + Decimal(restaurant_id) * Decimal("0.0001"),
            )
            for restaurant_id in range(1, 101)
        ]
        session.add_all(restaurants)

        menu_items = [
            MenuItem(
                id=(restaurant_id - 1) * len(dishes) + dish_id,
                restaurant_id=restaurant_id,
                dish_id=dish_id,
                price=Decimal(10 + dish_id),
            )
            for restaurant_id in range(1, 101)
            for dish_id in range(1, len(dishes) + 1)
        ]
        session.add_all(menu_items)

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
        print("Database initialized successfully!")


if __name__ == "__main__":
    asyncio.run(init_db())