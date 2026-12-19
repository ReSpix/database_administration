from __future__ import annotations

import asyncio
import logging
import math
import statistics
import time
from collections.abc import Awaitable
from collections import Counter
from dataclasses import dataclass, field

import httpx

from .api import ApiClient, HttpApiClient
from .core import SeededRNG
from .emulators import ClientEmulator, CourierEmulator, RestaurantEmulator
from .entities import Client, Courier, Restaurant

log = logging.getLogger("delivery_sim.load_test")


def linear_ramp_rate(elapsed: float, start_rps: float, target_rps: float, ramp_seconds: float) -> float:
    if ramp_seconds <= 0:
        raise ValueError("ramp_seconds must be positive")
    fraction = min(1.0, max(0.0, elapsed / ramp_seconds))
    return start_rps + (target_rps - start_rps) * fraction


def stepped_ramp_rate(
    elapsed: float,
    start_rps: float,
    target_rps: float,
    step_rps: float,
    step_seconds: float,
) -> float:
    if target_rps < start_rps or step_rps <= 0 or step_seconds <= 0:
        raise ValueError("Target must be >= start and ramp step values must be positive")
    steps = math.floor(max(0.0, elapsed) / step_seconds)
    return min(target_rps, start_rps + steps * step_rps)


@dataclass
class _RunStats:
    scheduled: int = 0
    dispatched: int = 0
    orders_created: int = 0
    recommendations_with_neighbors: int = 0
    succeeded: int = 0
    failed: int = 0
    dropped_in_flight: int = 0
    dropped_generator_lag: int = 0
    cancelled_during_drain: int = 0
    peak_in_flight: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    error_types: Counter[str] = field(default_factory=Counter)
    status_codes: Counter[str] = field(default_factory=Counter)
    endpoint_requests: Counter[str] = field(default_factory=Counter)
    endpoint_failures: Counter[str] = field(default_factory=Counter)
    endpoint_latencies_ms: dict[str, list[float]] = field(default_factory=dict)


def _endpoint_key(method: str, path: str) -> str:
    route = path.split("?", 1)[0].strip("/")
    segments = ["{id}" if part.isdecimal() else part for part in route.split("/")]
    return f"{method} /{'/'.join(segments)}"


class _TrackedApiClient(ApiClient):
    def __init__(self, client: HttpApiClient, stats: _RunStats) -> None:
        self._client = client
        self._stats = stats

    async def _track(self, method: str, path: str, request: Awaitable[dict]) -> dict:
        endpoint = _endpoint_key(method, path)
        self._stats.endpoint_requests[endpoint] += 1
        started = time.perf_counter()
        try:
            return await request
        except Exception:
            self._stats.endpoint_failures[endpoint] += 1
            raise
        finally:
            self._stats.endpoint_latencies_ms.setdefault(endpoint, []).append(
                (time.perf_counter() - started) * 1000
            )

    async def post(self, path: str, payload: dict | None = None) -> dict:
        return await self._track("POST", path, self._client.post(path, payload))

    async def get(self, path: str) -> dict:
        return await self._track("GET", path, self._client.get(path))

    async def put(self, path: str, payload: dict | None = None) -> dict:
        return await self._track("PUT", path, self._client.put(path, payload))

    async def close(self) -> None:
        await self._client.close()


_BURST_KINDS = (
    "health",
    "brands",
    "restaurants",
    "dishes",
    "orders",
    "clients",
    "couriers",
    "menu",
    "nearby",
    "available",
    "location",
    "create_order",
    "recommendations",
)
_BURST_WEIGHTS = (5, 10, 10, 10, 10, 5, 5, 10, 5, 5, 10, 15, 15)


async def run_http_ramp(
    api: HttpApiClient,
    clients: list[Client],
    restaurants: list[Restaurant],
    couriers: list[Courier],
    *,
    start_rps: float,
    target_rps: float,
    ramp_seconds: float,
    hold_seconds: float,
    request_interval: float,
    max_in_flight: int,
    seed: int,
    step_rps: float | None = None,
    step_seconds: float = 10.0,
) -> dict:
    if not clients or not restaurants or not couriers:
        raise ValueError("The HTTP ramp requires clients, restaurants, and couriers")
    if start_rps <= 0 or target_rps < start_rps:
        raise ValueError("RPS values must be positive and target_rps must be >= start_rps")
    if ramp_seconds <= 0 or hold_seconds < 0 or request_interval <= 0:
        raise ValueError("Ramp/interval must be positive and hold duration cannot be negative")
    if max_in_flight < 0:
        raise ValueError("max_in_flight cannot be negative")
    if step_rps is not None:
        if step_rps <= 0 or step_seconds <= 0:
            raise ValueError("Ramp step values must be positive")
        total_steps = math.ceil((target_rps - start_rps) / step_rps)
        expected_ramp_seconds = total_steps * step_seconds
        if total_steps and not math.isclose(
            ramp_seconds,
            expected_ramp_seconds,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "ramp_seconds must match the number and duration of configured ramp steps"
            )

    rng = SeededRNG(seed)
    stats = _RunStats()
    tracked_api = _TrackedApiClient(api, stats)
    client_emulators = [ClientEmulator(client, tracked_api) for client in clients]
    for emulator in client_emulators:
        emulator.rng = rng

    loop = asyncio.get_running_loop()
    started_at = loop.time()
    load_window = ramp_seconds + hold_seconds
    stops_at = started_at + load_window
    next_tick = started_at
    fractional_requests = 0.0
    in_flight: set[asyncio.Task[None]] = set()
    next_progress_log = started_at + 1.0
    announced_steps = 0
    total_steps = math.ceil((target_rps - start_rps) / step_rps) if step_rps else 0
    if step_rps is not None:
        print(f"Stress test starts at {start_rps:.0f} RPS", flush=True)

    clients_with_orders: dict[int, None] = {}

    async def send_request() -> None:
        request_started = time.perf_counter()
        kind = rng.weighted_choice(_BURST_KINDS, _BURST_WEIGHTS)
        client_index = int(rng.random() * len(clients))
        restaurant_index = int(rng.random() * len(restaurants))
        courier_index = int(rng.random() * len(couriers))
        try:
            if kind == "health":
                await tracked_api.get("/health")
            elif kind == "brands":
                await tracked_api.get("/brands")
            elif kind == "restaurants":
                await tracked_api.get("/restaurants")
            elif kind == "dishes":
                await tracked_api.get(
                    f"/dishes?restaurant_id={restaurants[restaurant_index].id}"
                )
            elif kind == "orders":
                await tracked_api.get("/orders")
            elif kind == "clients":
                await tracked_api.get("/clients")
            elif kind == "couriers":
                await tracked_api.get("/couriers")
            elif kind == "menu":
                await tracked_api.get(
                    f"/restaurants/{restaurants[restaurant_index].id}/menu-items"
                )
            elif kind == "nearby":
                await tracked_api.get(
                    f"/restaurants/{restaurants[restaurant_index].id}/couriers/nearby"
                )
            elif kind == "available":
                await tracked_api.get(
                    f"/couriers/{couriers[courier_index].id}/orders/available"
                )
            elif kind == "location":
                lon = 37.6173 + rng.random() * 0.01
                lat = 55.7558 + rng.random() * 0.01
                await tracked_api.put(
                    f"/couriers/{couriers[courier_index].id}/location",
                    {"longitude": lon, "latitude": lat},
                )
            elif kind == "recommendations":
                candidates = tuple(clients_with_orders)
                user_id = candidates[int(rng.random() * len(candidates))] if candidates else clients[client_index].id
                response = await tracked_api.get(f"/recommendations/{user_id}")
                stats.recommendations_with_neighbors += bool(response.get("similar_users"))
            elif kind == "create_order":
                await client_emulators[client_index].create_order(
                    restaurants[restaurant_index],
                    clients[client_index].home,
                )
                stats.orders_created += 1
                clients_with_orders[clients[client_index].id] = None
            stats.succeeded += 1
        except httpx.HTTPStatusError as exc:
            stats.failed += 1
            stats.status_codes[str(exc.response.status_code)] += 1
        except Exception as exc:  # noqa: BLE001
            stats.failed += 1
            stats.error_types[type(exc).__name__] += 1
        finally:
            stats.latencies_ms.append(
                (time.perf_counter() - request_started) * 1000
            )

    while True:
        now = loop.time()
        if now < next_tick:
            await asyncio.sleep(next_tick - now)
            now = loop.time()
        if now >= stops_at:
            break

        elapsed = now - started_at
        if step_rps is None:
            current_rps = linear_ramp_rate(
                elapsed,
                start_rps,
                target_rps,
                ramp_seconds,
            )
        else:
            current_rps = stepped_ramp_rate(
                elapsed,
                start_rps,
                target_rps,
                step_rps,
                step_seconds,
            )
            elapsed_steps = min(total_steps, math.floor(elapsed / step_seconds))
            while announced_steps < elapsed_steps:
                announced_steps += 1
                step_target = min(target_rps, start_rps + announced_steps * step_rps)
                print(
                    f"Ramp step {announced_steps}/{total_steps}: "
                    f"target increased to {step_target:.0f} RPS",
                    flush=True,
                )

        fractional_requests += current_rps * request_interval
        due = int(fractional_requests)
        fractional_requests -= due
        stats.scheduled += due

        late_by = now - next_tick
        if late_by >= request_interval:
            missed_ticks = int(late_by / request_interval)
            missed = int(current_rps * request_interval * missed_ticks)
            stats.scheduled += missed
            stats.dropped_generator_lag += missed
            next_tick = now

        for _ in range(due):
            if max_in_flight > 0 and len(in_flight) >= max_in_flight:
                stats.dropped_in_flight += 1
                continue
            task = asyncio.create_task(send_request())
            in_flight.add(task)
            task.add_done_callback(in_flight.discard)
            stats.dispatched += 1

        stats.peak_in_flight = max(stats.peak_in_flight, len(in_flight))
        if now >= next_progress_log:
            log.info(
                "HTTP ramp %.1fs/%.1fs target=%.0f/s dispatched=%d "
                "completed=%d failed=%d in_flight=%d",
                elapsed,
                load_window,
                current_rps,
                stats.dispatched,
                stats.succeeded,
                stats.failed,
                len(in_flight),
            )
            next_progress_log = now + 1.0
        next_tick += request_interval
        if next_tick <= loop.time():
            next_tick = loop.time() + request_interval

    schedule_ended_at = loop.time()
    if in_flight:
        _, pending = await asyncio.wait(tuple(in_flight), timeout=5.0)
        stats.cancelled_during_drain = len(pending)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    finished_at = loop.time()

    total_http_requests = sum(stats.endpoint_requests.values())
    measured_window = max(schedule_ended_at - started_at, 0.001)
    completed_window = max(finished_at - started_at, 0.001)
    ordered_latencies = sorted(stats.latencies_ms)

    def latency_summary(values: list[float]) -> dict[str, float | int | None]:
        ordered = sorted(values)

        def value_at(fraction: float) -> float | None:
            if not ordered:
                return None
            index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
            return round(ordered[index], 2)

        return {
            "count": len(ordered),
            "mean": round(statistics.mean(ordered), 2) if ordered else None,
            "p50": value_at(0.50),
            "p95": value_at(0.95),
            "p99": value_at(0.99),
        }

    return {
        "target_start_rps": start_rps,
        "target_peak_rps": target_rps,
        "ramp_seconds": ramp_seconds,
        "hold_seconds": hold_seconds,
        "duration_seconds": load_window,
        "load_window_seconds": round(measured_window, 2),
        "scheduled_requests": stats.scheduled,
        "dispatched_requests": stats.dispatched,
        "successful_requests": stats.succeeded,
        "failed_requests": stats.failed,
        "orders_created": stats.orders_created,
        "recommendations_with_neighbors": stats.recommendations_with_neighbors,
        "dropped_in_flight_limit": stats.dropped_in_flight,
        "dropped_generator_lag": stats.dropped_generator_lag,
        "cancelled_during_drain": stats.cancelled_during_drain,
        "peak_in_flight": stats.peak_in_flight,
        "scheduled_rps": round(stats.scheduled / measured_window, 2),
        "dispatched_rps": round(stats.dispatched / measured_window, 2),
        "successful_rps": round(stats.succeeded / completed_window, 2),
        "total_http_requests": total_http_requests,
        "http_requests_per_second": round(total_http_requests / completed_window, 2),
        "drain_seconds": round(finished_at - schedule_ended_at, 2),
        "target_rps_timeline": [
            round(
                stepped_ramp_rate(
                    second * step_seconds,
                    start_rps,
                    target_rps,
                    step_rps,
                    step_seconds,
                )
                if step_rps is not None
                else linear_ramp_rate(
                    second,
                    start_rps,
                    target_rps,
                    ramp_seconds,
                ),
                2,
            )
            for second in (
                range(
                    math.ceil(load_window / step_seconds)
                )
                if step_rps is not None
                else range(math.ceil(load_window))
            )
        ],
        "status_codes": dict(stats.status_codes),
        "error_types": dict(stats.error_types),
        "endpoint_requests": dict(sorted(stats.endpoint_requests.items())),
        "endpoint_failures": dict(sorted(stats.endpoint_failures.items())),
        "endpoint_latency_ms": {
            endpoint: latency_summary(values)
            for endpoint, values in sorted(stats.endpoint_latencies_ms.items())
        },
        "request_latency_ms": latency_summary(ordered_latencies),
    }


async def run_http_burst(
    api: HttpApiClient,
    clients: list[Client],
    restaurants: list[Restaurant],
    couriers: list[Courier],
    *,
    target_rps: float,
    duration: float,
    request_interval: float,
    max_in_flight: int,
    seed: int,
) -> dict:
    return await run_http_ramp(
        api,
        clients,
        restaurants,
        couriers,
        start_rps=target_rps,
        target_rps=target_rps,
        ramp_seconds=duration,
        hold_seconds=0,
        request_interval=request_interval,
        max_in_flight=max_in_flight,
        seed=seed,
    )


async def run_order_ramp(
    api: HttpApiClient,
    clients: list[Client],
    restaurants: list[Restaurant],
    couriers: list[Courier],
    *,
    start_rps: float,
    target_rps: float,
    ramp_seconds: float,
    hold_seconds: float,
    request_interval: float,
    max_in_flight: int,
    seed: int,
    step_rps: float | None = None,
    step_seconds: float = 10.0,
) -> dict:
    if not clients or not restaurants or not couriers:
        raise ValueError("The order lifecycle ramp requires clients, restaurants, and couriers")
    if start_rps <= 0 or target_rps < start_rps:
        raise ValueError("RPS values must be positive and target_rps must be >= start_rps")
    if ramp_seconds <= 0 or hold_seconds < 0 or request_interval <= 0:
        raise ValueError("Ramp/interval must be positive and hold duration cannot be negative")
    if max_in_flight < 1:
        raise ValueError("max_in_flight must be positive")
    if step_rps is not None and (step_rps <= 0 or step_seconds <= 0):
        raise ValueError("Ramp step values must be positive")
    if step_rps is not None:
        total_steps = math.ceil((target_rps - start_rps) / step_rps)
        expected_ramp_seconds = total_steps * step_seconds
        if total_steps and not math.isclose(
            ramp_seconds,
            expected_ramp_seconds,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "ramp_seconds must match the number and duration of configured ramp steps"
            )

    rng = SeededRNG(seed)
    stats = _RunStats()
    tracked_api = _TrackedApiClient(api, stats)
    client_emulators = [ClientEmulator(client, tracked_api) for client in clients]
    for emulator in client_emulators:
        emulator.rng = rng
    restaurant_emulators = [
        RestaurantEmulator(restaurant, tracked_api, rng)
        for restaurant in restaurants
    ]
    courier_emulators = [
        CourierEmulator(courier, tracked_api, rng)
        for courier in couriers
    ]
    ready_orders: dict[int, tuple[int, int, float]] = {}
    ready_orders_lock = asyncio.Lock()
    ready_orders_changed = asyncio.Event()
    producers_done = asyncio.Event()
    drain_deadline: float | None = None

    loop = asyncio.get_running_loop()
    started_at = loop.time()
    load_window = ramp_seconds + hold_seconds
    stops_at = started_at + load_window
    next_tick = started_at
    fractional_requests = 0.0
    request_index = 0
    in_flight: set[asyncio.Task[None]] = set()
    next_progress_log = started_at + 1.0
    announced_steps = 0
    total_steps = math.ceil((target_rps - start_rps) / step_rps) if step_rps else 0
    if step_rps is not None:
        print(f"Stress test starts at {start_rps:.0f} RPS", flush=True)

    async def send_order(
        client_index: int,
        restaurant_index: int,
    ) -> None:
        request_started = time.perf_counter()
        try:
            restaurant = restaurants[restaurant_index]

            await tracked_api.get("/brands")
            await tracked_api.get("/restaurants")
            await tracked_api.get(f"/dishes?restaurant_id={restaurant.id}")
            order_id = await client_emulators[client_index].create_order(
                restaurant,
                clients[client_index].home,
            )
            stats.orders_created += 1
            await restaurant_emulators[restaurant_index].accept(order_id)
            await restaurant_emulators[restaurant_index].mark_ready(order_id)
            async with ready_orders_lock:
                ready_orders[order_id] = (
                    restaurant_index,
                    client_index,
                    request_started,
                )
                ready_orders_changed.set()
        except httpx.HTTPStatusError as exc:
            stats.failed += 1
            stats.status_codes[str(exc.response.status_code)] += 1
        except Exception as exc:  # noqa: BLE001
            stats.failed += 1
            stats.error_types[type(exc).__name__] += 1

    async def courier_worker(courier_index: int) -> None:
        courier = courier_emulators[courier_index]
        available_path = f"/couriers/{courier.courier.id}/orders/available"

        while True:
            selected_order: tuple[dict, tuple[int, int, float]] | None = None
            try:
                async with ready_orders_lock:
                    if not ready_orders:
                        if producers_done.is_set():
                            return
                        ready_orders_changed.clear()
                        should_wait = True
                    else:
                        ready_orders_changed.clear()
                        should_wait = False
                if should_wait:
                    try:
                        await asyncio.wait_for(
                            ready_orders_changed.wait(),
                            timeout=0.05,
                        )
                    except asyncio.TimeoutError:
                        pass
                    continue

                available_orders = await tracked_api.get(available_path)
                if isinstance(available_orders, list):
                    for order in available_orders:
                        if not isinstance(order, dict):
                            continue
                        order_id = order.get("id")
                        async with ready_orders_lock:
                            metadata = ready_orders.pop(order_id, None)
                        if metadata is None:
                            continue
                        try:
                            await tracked_api.post(
                                f"/couriers/{courier.courier.id}/orders/{order_id}/accept",
                                {},
                            )
                        except httpx.HTTPStatusError as exc:
                            if exc.response.status_code != 409:
                                async with ready_orders_lock:
                                    ready_orders[order_id] = metadata
                            raise
                        except Exception:
                            async with ready_orders_lock:
                                ready_orders[order_id] = metadata
                            raise
                        selected_order = (order, metadata)
                        break
            except httpx.HTTPStatusError as exc:
                stats.failed += 1
                stats.status_codes[str(exc.response.status_code)] += 1
            except Exception as exc:  # noqa: BLE001
                stats.failed += 1
                stats.error_types[type(exc).__name__] += 1

            if selected_order is None:
                if (
                    producers_done.is_set()
                    and drain_deadline is not None
                    and loop.time() >= drain_deadline
                ):
                    async with ready_orders_lock:
                        abandoned = len(ready_orders)
                        ready_orders.clear()
                    if abandoned:
                        stats.failed += abandoned
                        stats.error_types["CourierDrainTimeout"] += abandoned
                    return
                try:
                    await asyncio.wait_for(ready_orders_changed.wait(), timeout=0.05)
                except asyncio.TimeoutError:
                    pass
                continue

            order, (restaurant_index, client_index, request_started) = selected_order
            order_id = int(order["id"])
            try:
                await courier.heartbeat()
                courier.courier.position = restaurants[restaurant_index].position
                await courier.heartbeat()
                await tracked_api.post(
                    f"/couriers/{courier.courier.id}/orders/{order_id}/pickup",
                    {},
                )
                courier.courier.position = clients[client_index].home
                await courier.heartbeat()
                await tracked_api.post(
                    f"/couriers/{courier.courier.id}/orders/{order_id}/deliver",
                    {},
                )
            except httpx.HTTPStatusError as exc:
                stats.failed += 1
                stats.status_codes[str(exc.response.status_code)] += 1
            except Exception as exc:  # noqa: BLE001
                stats.failed += 1
                stats.error_types[type(exc).__name__] += 1
            else:
                stats.succeeded += 1
            finally:
                stats.latencies_ms.append(
                    (time.perf_counter() - request_started) * 1000
                )

    courier_workers = [
        asyncio.create_task(courier_worker(index))
        for index in range(len(couriers))
    ]

    while True:
        now = loop.time()
        if now < next_tick:
            await asyncio.sleep(next_tick - now)
            now = loop.time()
        if now >= stops_at:
            break

        elapsed = now - started_at
        if step_rps is None:
            current_rps = linear_ramp_rate(elapsed, start_rps, target_rps, ramp_seconds)
        else:
            current_rps = stepped_ramp_rate(
                elapsed,
                start_rps,
                target_rps,
                step_rps,
                step_seconds,
            )
            elapsed_steps = min(total_steps, math.floor(elapsed / step_seconds))
            while announced_steps < elapsed_steps:
                announced_steps += 1
                step_target = min(target_rps, start_rps + announced_steps * step_rps)
                print(
                    f"Ramp step {announced_steps}/{total_steps}: "
                    f"target increased to {step_target:.0f} RPS",
                    flush=True,
                )
        fractional_requests += current_rps * request_interval
        due = int(fractional_requests)
        fractional_requests -= due
        stats.scheduled += due

        completed_tasks = [task for task in in_flight if task.done()]
        in_flight.difference_update(completed_tasks)
        late_by = now - next_tick
        if late_by >= request_interval:
            missed_ticks = int(late_by / request_interval)
            missed_rate = current_rps
            skipped = int(missed_rate * request_interval * missed_ticks)
            stats.scheduled += skipped
            stats.dropped_generator_lag += skipped
            next_tick = now

        for _ in range(due):
            if len(in_flight) >= max_in_flight:
                stats.dropped_in_flight += 1
                continue

            index = request_index
            request_index += 1
            task = asyncio.create_task(
                send_order(
                    index % len(clients),
                    index % len(restaurants),
                )
            )
            in_flight.add(task)
            task.add_done_callback(in_flight.discard)
            stats.dispatched += 1

        stats.peak_in_flight = max(stats.peak_in_flight, len(in_flight))
        if now >= next_progress_log:
            log.info(
                "Ramp %.1fs/%.1fs target_orders=%.0f/s dispatched=%d created=%d "
                "delivered=%d failed=%d ready=%d in_flight=%d dropped=%d",
                elapsed,
                load_window,
                current_rps,
                stats.dispatched,
                stats.orders_created,
                stats.succeeded,
                stats.failed,
                len(ready_orders),
                len(in_flight),
                stats.dropped_in_flight + stats.dropped_generator_lag,
            )
            next_progress_log = now + 1.0

        next_tick += request_interval
        if next_tick <= loop.time():
            next_tick = loop.time() + request_interval

    schedule_ended_at = loop.time()
    if in_flight:
        await asyncio.gather(*tuple(in_flight))
    drain_deadline = loop.time() + 30.0
    producers_done.set()
    ready_orders_changed.set()
    await asyncio.gather(*courier_workers)
    finished_at = loop.time()

    sorted_latencies = sorted(stats.latencies_ms)

    measured_window = max(schedule_ended_at - started_at, 0.001)
    completed_window = max(finished_at - started_at, 0.001)

    def latency_summary(values: list[float]) -> dict[str, float | int | None]:
        ordered = sorted(values)

        def value_at(fraction: float) -> float | None:
            if not ordered:
                return None
            index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
            return round(ordered[index], 2)

        return {
            "count": len(ordered),
            "mean": round(statistics.mean(ordered), 2) if ordered else None,
            "p50": value_at(0.50),
            "p95": value_at(0.95),
            "p99": value_at(0.99),
        }

    total_http_requests = sum(stats.endpoint_requests.values())
    return {
        "target_start_rps": start_rps,
        "target_peak_rps": target_rps,
        "ramp_seconds": ramp_seconds,
        "hold_seconds": hold_seconds,
        "load_window_seconds": round(measured_window, 2),
        "scheduled_requests": stats.scheduled,
        "dispatched_requests": stats.dispatched,
        "orders_created": stats.orders_created,
        "successful_requests": stats.orders_created,
        "failed_requests": stats.failed,
        "completed_order_workflows": stats.succeeded,
        "failed_order_workflows": stats.failed,
        "dropped_in_flight_limit": stats.dropped_in_flight,
        "dropped_generator_lag": stats.dropped_generator_lag,
        "peak_in_flight": stats.peak_in_flight,
        "dispatched_rps": round(stats.dispatched / measured_window, 2),
        "successful_rps": round(stats.orders_created / measured_window, 2),
        "completed_workflow_rps": round(stats.succeeded / completed_window, 2),
        "total_http_requests": total_http_requests,
        "http_requests_per_second": round(total_http_requests / completed_window, 2),
        "drain_seconds": round(finished_at - schedule_ended_at, 2),
        "status_codes": dict(stats.status_codes),
        "error_types": dict(stats.error_types),
        "endpoint_requests": dict(sorted(stats.endpoint_requests.items())),
        "endpoint_failures": dict(sorted(stats.endpoint_failures.items())),
        "endpoint_latency_ms": {
            endpoint: latency_summary(values)
            for endpoint, values in sorted(stats.endpoint_latencies_ms.items())
        },
        "workflow_latency_ms": latency_summary(sorted_latencies),
    }
