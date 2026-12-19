"""Index users by the ingredients in their recent orders."""

import asyncio
import logging

from prometheus_client import Counter
from sqlalchemy import select

from backend.database.models import Order

from backend.database.session import async_session_factory, engine
from backend.recommendations.flavorgraph import orders_to_binary_vector
from backend.recommendations.profiler import get_recent_dishes
from backend.recommendations.qdrant import VectorItem, init_qdrant, upsert_point

logger = logging.getLogger(__name__)
refresh_results = Counter(
    "flavorgraph_profile_refresh_total", "FlavorGraph profile indexing outcomes", ("result",)
)
user_locks = tuple(asyncio.Lock() for _ in range(128))


async def refresh_user_embedding(user_id: int, *, raise_on_error: bool = False) -> None:
    try:
        async with user_locks[user_id % len(user_locks)]:
            async with async_session_factory() as session:
                orders = await get_recent_dishes(session, user_id)

            vector = orders_to_binary_vector(orders)
            if vector is not None:
                await asyncio.to_thread(upsert_point, VectorItem(id=user_id, vector=vector.tolist()))
                refresh_results.labels("indexed").inc()
            else:
                refresh_results.labels("empty").inc()
    except Exception:
        refresh_results.labels("error").inc()
        logger.exception("Failed to refresh FlavorGraph profile for user %s", user_id)
        if raise_on_error:
            raise


async def reindex_order_history() -> None:
    try:
        await asyncio.to_thread(init_qdrant)
        async with async_session_factory() as session:
            user_ids = (await session.scalars(select(Order.client_id).distinct())).all()
        for user_id in user_ids:
            await refresh_user_embedding(user_id, raise_on_error=True)
        print(f"Processed order histories: {len(user_ids)}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(reindex_order_history())
