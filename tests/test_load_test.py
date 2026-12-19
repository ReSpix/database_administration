import asyncio
from contextlib import redirect_stdout
from io import StringIO

from generator.core import Point, SeededRNG
from generator.entities import Client, Courier, MenuItem, Restaurant
from generator.load_test import (
    linear_ramp_rate,
    run_http_burst,
    run_http_ramp,
    run_order_ramp,
    stepped_ramp_rate,
)
from generator.scenarios import create_scenario_entities, get_scenario


class DelayedApi:
    def __init__(self, delay: float = 0.03) -> None:
        self.delay = delay
        self.active = 0
        self.peak_active = 0
        self.completed = 0
        self.calls: list[tuple[str, str]] = []
        self.order_states: dict[int, str] = {}

    async def post(self, path: str, payload: dict | None = None) -> dict:
        self.calls.append(("POST", path))
        await self._delay()
        parts = path.strip("/").split("/")
        if path == "/orders":
            self.completed += 1
            self.order_states[self.completed] = "new"
            return {"id": self.completed}
        if parts[0] == "restaurants" and parts[-1] == "accept":
            self.order_states[int(parts[-2])] = "accepted"
        elif parts[0] == "restaurants" and parts[-1] == "ready":
            self.order_states[int(parts[-2])] = "ready"
        elif parts[0] == "couriers" and parts[-1] == "accept":
            self.order_states[int(parts[-2])] = "assigned"
        elif parts[0] == "couriers" and parts[-1] == "pickup":
            self.order_states[int(parts[-2])] = "picked_up"
        elif parts[0] == "couriers" and parts[-1] == "deliver":
            self.order_states[int(parts[-2])] = "delivered"
        return {"ok": True}

    async def get(self, path: str) -> list[dict] | dict:
        self.calls.append(("GET", path))
        await self._delay()
        if path.endswith("/orders/available"):
            return [
                {"id": order_id}
                for order_id, status in self.order_states.items()
                if status == "ready"
            ][:100]
        return []

    async def put(self, path: str, payload: dict | None = None) -> dict:
        self.calls.append(("PUT", path))
        await self._delay()
        return {"ok": True}

    async def _delay(self) -> None:
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.active -= 1


def test_linear_ramp_rate_reaches_endpoints_and_midpoint():
    assert linear_ramp_rate(0, 100, 5000, 30) == 100
    assert linear_ramp_rate(15, 100, 5000, 30) == 2550
    assert linear_ramp_rate(30, 100, 5000, 30) == 5000


def test_stepped_ramp_increases_by_configured_amount_at_each_interval():
    assert stepped_ramp_rate(0, 10, 100, 10, 10) == 10
    assert stepped_ramp_rate(9.99, 10, 100, 10, 10) == 10
    assert stepped_ramp_rate(10, 10, 100, 10, 10) == 20
    assert stepped_ramp_rate(90, 10, 100, 10, 10) == 100


def test_stress_scenario_reaches_peak_on_configured_schedule():
    scenario = get_scenario("stress_test")

    assert scenario is not None
    assert (
        scenario.ramp_start_rps,
        scenario.ramp_target_rps,
        scenario.ramp_duration,
        scenario.ramp_hold_duration,
    ) == (10, 100, 90, 10)
    assert scenario.ramp_step_rps == 10
    assert scenario.ramp_step_seconds == 10
    assert scenario.http_ramp is True
    assert scenario.duration == 100
    assert scenario.max_in_flight_requests == 0
    assert scenario.num_clients == 1000
    assert scenario.num_restaurants == 100
    assert scenario.num_couriers == 500
    assert scenario.num_menu_items == 11


def test_fast_burst_has_large_entity_catalog():
    scenario = get_scenario("fast_burst")

    assert scenario is not None
    assert scenario.burst_target_rps == 5000
    assert scenario.burst_duration == 10
    assert scenario.max_in_flight_requests == 0
    clients, restaurants, couriers = create_scenario_entities(
        scenario,
        SeededRNG(42),
    )
    assert len(clients) == 1000
    assert len(restaurants) == 100
    assert len(couriers) == 500
    assert all(len(restaurant.menu_items) == 11 for restaurant in restaurants)


async def test_http_burst_sends_mixed_real_requests():
    api = DelayedApi(delay=0.001)
    clients = [Client(1, Point(10, 10))]
    restaurants = [
        Restaurant(
            id=1,
            position=Point(0, 0),
            cuisine="test",
            prep_mean=1,
            prep_sigma=0.1,
            capacity=1,
            menu_items=[MenuItem(1, 1, "Test dish", 1.0)],
        )
    ]
    couriers = [Courier(1, Point(0, 0), speed_mean=5, speed_sigma=0.5)]

    result = await run_http_burst(
        api,
        clients,
        restaurants,
        couriers,
        target_rps=1000,
        duration=0.1,
        request_interval=0.001,
        max_in_flight=0,
        seed=42,
    )

    assert result["scheduled_requests"] >= 90
    assert result["dispatched_requests"] + result["dropped_generator_lag"] == result["scheduled_requests"]
    assert result["total_http_requests"] == len(api.calls)
    assert result["dropped_in_flight_limit"] == 0
    assert len(result["endpoint_requests"]) >= 5


async def test_http_ramp_uses_exact_10_rps_steps():
    api = DelayedApi(delay=0.001)
    clients = [Client(1, Point(10, 10))]
    restaurants = [
        Restaurant(
            id=1,
            position=Point(0, 0),
            cuisine="test",
            prep_mean=1,
            prep_sigma=0.1,
            capacity=1,
            menu_items=[MenuItem(1, 1, "Test dish", 1.0)],
        )
    ]
    couriers = [Courier(1, Point(0, 0), speed_mean=5, speed_sigma=0.5)]

    result = await run_http_ramp(
        api,
        clients,
        restaurants,
        couriers,
        start_rps=10,
        target_rps=20,
        ramp_seconds=0.01,
        hold_seconds=0.02,
        request_interval=0.001,
        max_in_flight=0,
        seed=42,
        step_rps=10,
        step_seconds=0.01,
    )

    assert result["target_rps_timeline"] == [10, 20, 20]
    assert result["load_window_seconds"] == 0.03
    assert result["drain_seconds"] <= 5


async def test_order_ramp_exercises_full_order_lifecycle():
    api = DelayedApi(delay=0.001)
    clients = [Client(1, Point(10, 10))]
    restaurants = [
        Restaurant(
            id=1,
            position=Point(0, 0),
            cuisine="test",
            prep_mean=1,
            prep_sigma=0.1,
            capacity=1,
            menu_items=[MenuItem(1, 1, "Test dish", 1.0)],
        )
    ]
    couriers = [Courier(1, Point(0, 0), speed_mean=5, speed_sigma=0.5)]

    result = await run_order_ramp(
        api,
        clients,
        restaurants,
        couriers,
        start_rps=100,
        target_rps=100,
        ramp_seconds=0.01,
        hold_seconds=0,
        request_interval=0.01,
        max_in_flight=10,
        seed=42,
    )

    assert {
        ("GET", "/brands"),
        ("GET", "/restaurants"),
        ("GET", "/dishes?restaurant_id=1"),
        ("POST", "/orders"),
        ("POST", "/restaurants/1/orders/1/accept"),
        ("POST", "/restaurants/1/orders/1/ready"),
        ("PUT", "/couriers/1/location"),
        ("GET", "/couriers/1/orders/available"),
        ("POST", "/couriers/1/orders/1/accept"),
        ("POST", "/couriers/1/orders/1/pickup"),
        ("POST", "/couriers/1/orders/1/deliver"),
    }.issubset(set(api.calls))
    assert result["total_http_requests"] == len(api.calls)
    assert result["orders_created"] == api.completed
    assert result["completed_order_workflows"] == api.completed
    assert result["endpoint_requests"]["GET /dishes"] == api.completed
    assert result["workflow_latency_ms"]["count"] == api.completed


async def test_order_ramp_drains_orders_beyond_available_list_limit():
    api = DelayedApi(delay=0.001)
    clients = [Client(1, Point(10, 10))]
    restaurants = [
        Restaurant(
            id=1,
            position=Point(0, 0),
            cuisine="test",
            prep_mean=1,
            prep_sigma=0.1,
            capacity=1,
            menu_items=[MenuItem(1, 1, "Test dish", 1.0)],
        )
    ]
    couriers = [
        Courier(index, Point(0, 0), speed_mean=5, speed_sigma=0.5)
        for index in range(1, 16)
    ]

    result = await run_order_ramp(
        api,
        clients,
        restaurants,
        couriers,
        start_rps=1000,
        target_rps=1000,
        ramp_seconds=0.25,
        hold_seconds=0,
        request_interval=0.01,
        max_in_flight=1000,
        seed=42,
    )

    assert result["orders_created"] > 100
    assert result["completed_order_workflows"] == result["orders_created"]


async def test_order_ramp_prints_each_step_to_console():
    api = DelayedApi()
    clients = [Client(1, Point(10, 10))]
    restaurants = [
        Restaurant(
            id=1,
            position=Point(0, 0),
            cuisine="test",
            prep_mean=1,
            prep_sigma=0.1,
            capacity=1,
            menu_items=[MenuItem(1, 1, "Test dish", 1.0)],
        )
    ]
    couriers = [Courier(1, Point(0, 0), speed_mean=5, speed_sigma=0.5)]
    output = StringIO()

    with redirect_stdout(output):
        await run_order_ramp(
            api,
            clients,
            restaurants,
            couriers,
            start_rps=10,
            target_rps=20,
            ramp_seconds=0.02,
            hold_seconds=0.08,
            request_interval=0.005,
            max_in_flight=10,
            seed=42,
            step_rps=5,
            step_seconds=0.01,
        )

    assert "Ramp step 1/2: target increased to 15 RPS" in output.getvalue()
    assert "Ramp step 2/2: target increased to 20 RPS" in output.getvalue()


async def test_order_ramp_respects_in_flight_ceiling():
    api = DelayedApi()
    clients = [Client(1, Point(10, 10))]
    restaurants = [
        Restaurant(
            id=1,
            position=Point(0, 0),
            cuisine="test",
            prep_mean=1,
            prep_sigma=0.1,
            capacity=1,
            menu_items=[MenuItem(1, 1, "Test dish", 1.0)],
        )
    ]
    couriers = [Courier(1, Point(0, 0), speed_mean=5, speed_sigma=0.5)]

    result = await run_order_ramp(
        api,
        clients,
        restaurants,
        couriers,
        start_rps=100,
        target_rps=500,
        ramp_seconds=0.05,
        hold_seconds=0.05,
        request_interval=0.01,
        max_in_flight=1,
        seed=42,
    )

    assert result["peak_in_flight"] <= 1
    assert result["dropped_in_flight_limit"] > 0
    assert result["successful_requests"] == api.completed
