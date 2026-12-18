# Food Delivery API

Минимальная основа API сервиса доставки еды на FastAPI с асинхронными
сессиями SQLAlchemy и PostgreSQL.

## Запуск

Установить зависимости и запустить PostgreSQL и Redis:

```powershell
uv sync
docker compose up -d postgres redis
```

Запустить API из корня проекта:

```powershell
uv run python -m backend.init_db
uv run uvicorn backend.main:app --reload
```

Или запустить API вместе с PostgreSQL и Redis в Docker:

```powershell
docker compose up --build backend
```

Для запуска API вместе с Prometheus и Grafana:

```powershell
docker compose up --build backend prometheus grafana
```

Метрики HTTP-запросов FastAPI собираются готовой инструментализацией
`prometheus-fastapi-instrumentator` и доступны на `http://localhost:8000/metrics`.
Prometheus доступен на `http://localhost:9090`, Grafana — на
`http://localhost:3000` (по умолчанию `admin` / `admin`). В Grafana источник
Prometheus и дашборд API настраиваются автоматически. Для изменения пароля
задайте `GRAFANA_ADMIN_USER` и `GRAFANA_ADMIN_PASSWORD` в окружении.

При запуске через Docker Compose сервис `db-init` автоматически создаёт таблицы
и тестовые данные после готовности PostgreSQL и до запуска API. При локальном
запуске сначала выполните `backend.init_db`, как показано выше.

## Нагрузочный тест

Сценарий `fast_burst` — быстрый локальный стресс-тест без ramp. Он отправляет
ровно 5000 HTTP-запросов в секунду в течение 10 секунд (50 000 вызовов).
Нагрузка распределена по реальным endpoint-ам: каталог, private-списки,
меню ресторана, поиск курьеров, доступные заказы, обновление координат и
создание заказов. Ограничение in-flight отключено, поэтому генератор не
отбрасывает запланированные вызовы при медленной работе API.

Для `fast_burst` генератор создаёт 1000 клиентов, 100 ресторанов и 500
курьеров. Тестовая база расширена до 100 ресторанов, 1000 клиентов,
500 курьеров и 1100 menu items. Чтобы пересоздать расширенный seed на уже
существующей БД, выполните:

```powershell
docker compose up --build --force-recreate db-init
```

Затем задайте в `.env` `SIM_SCENARIO=fast_burst` и `SIM_QUICK=false`, после чего:

```powershell
docker compose up --build --force-recreate sim
```

Сценарий `stress_test` — плавный HTTP-ramp без workflow-очереди. Он отправляет
реальные запросы к catalog/private/restaurant/courier endpoint-ам:
0–10 секунд — 10 req/s, 10–20 секунд — 20 req/s, ..., 90–100 секунд —
100 req/s. Ramp длится 90 секунд, затем пик 100 req/s удерживается 10 секунд.
Общий тест длится 100 секунд; остаточные задачи ограничены 5-секундным drain.

Для этого сценария используются 1000 клиентов, 100 ресторанов и 500 курьеров.
Ограничение in-flight отключено. Итоговый JSON содержит целевой timeline,
запланированный и фактический RPS, счётчики endpoint-ов, ошибки, задержки и
количество отменённых задач drain.

Запускайте только на локальной тестовой базе: перед прогоном генератор очищает
таблицы заказов. Для Docker Compose задайте в `.env` `SIM_SCENARIO=stress_test`
и `SIM_QUICK=false`, затем выполните:

```powershell
docker compose up --build --force-recreate sim
```

Для защиты от случайной нагрузки на удалённые системы этот профиль принимает
только loopback-адреса и локальные Compose-имена `backend`/`postgres`.

После запуска API будет доступен по адресу `http://localhost:8000`; интерактивная
документация — `http://localhost:8000/docs`. Сборки сервисов описаны в
`backend/Dockerfile` и `generator/Dockerfile`.

По умолчанию используется `postgresql+asyncpg://postgres:postgres@localhost:5432/database`.
Для другой базы задайте переменную окружения `DATABASE_URL` в формате SQLAlchemy
для асинхронного драйвера.

Redis доступен по умолчанию по адресу `redis://localhost:6379/0`. Для изменения
адреса задайте `REDIS_URL`. Координаты курьеров записываются в Redis GEO с помощью
`save_courier_location`, а `find_nearby_couriers` возвращает ID ближайших курьеров
в заданном радиусе в километрах (по умолчанию не более 10).

FastEmbed использует `FASTEMBED_CACHE_PATH`. В Compose этот путь установлен в
`/app/model_cache`, а каталог сохраняется в named volume `fastembed_model`.
Переменная `HF_HOME` и отдельный Hugging Face volume здесь не нужны: FastEmbed
сам передаёт путь кэша в `huggingface_hub.snapshot_download`.

## API

Первая версия использует ID клиентов, ресторанов и курьеров в URL или теле
запроса; авторизации пока нет.

- `GET /brands`, `GET /restaurants`, `GET /dishes` — каталог; рестораны можно
  отфильтровать по `brand_id`, блюда — по `brand_id` и/или `restaurant_id`.
- `POST /orders` — создать заказ для существующего клиента. Тело содержит
  `client_id`, `restaurant_id`, адрес доставки, координаты и список
  `menu_item_id` с количеством.
- `GET /clients/{client_id}/orders/{order_id}/status` — статус заказа клиента.
- `GET /restaurants/{restaurant_id}/menu-items` — меню, включая недоступные
  позиции; `POST /restaurants/{restaurant_id}/menu-items` добавляет блюдо бренда
  в меню, `PATCH /restaurants/{restaurant_id}/menu-items/{menu_item_id}` меняет
  цену и/или доступность.
- `POST /restaurants/{restaurant_id}/orders/{order_id}/accept` и
  `POST /restaurants/{restaurant_id}/orders/{order_id}/ready` — принять заказ
  и отметить его готовым. В запросе `ready` можно передать
  `estimated_ready_at`.
- `GET /restaurants/{restaurant_id}/couriers/nearby` — ближайшие курьеры из
  Redis GEO; доступны параметры `radius_km` и `limit`.
- `PUT /couriers/{courier_id}/location` — обновить координаты курьера в Redis.
- `GET /couriers/{courier_id}/orders/available` — доступные готовые заказы;
  `POST /couriers/{courier_id}/orders/{order_id}/accept`, `/pickup` и `/deliver`
  — принять доставку, забрать и подтвердить доставку.

Статусы заказа переходят по цепочке `new` → `accepted` → `ready` → `assigned` →
`picked_up` → `delivered`. Первая операция создаёт используемые записи статусов,
если их ещё нет в таблице.

## Тесты

Установить тестовые зависимости и запустить тесты:

```powershell
uv sync --group dev
uv run pytest
```

Проверка доступности API: `GET http://127.0.0.1:8000/health`.
Документация OpenAPI доступна по адресу `http://127.0.0.1:8000/docs`.
