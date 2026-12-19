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
uv run python -m backend.run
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
`prometheus-fastapi-instrumentator` и доступны на `http://localhost:8001/metrics`.
В Docker API и metrics-server работают отдельными процессами в одном контейнере
и обмениваются данными через `PROMETHEUS_MULTIPROC_DIR`.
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

### Запуск стресс-теста FlavorGraph

Из каталога этой ветки запустите отдельный локальный стенд. Имя Compose-проекта
выделяет ему собственные тома. Генератор очищает заказы перед прогоном.

```bash
docker compose -p flavorgraph-stress up -d --build --wait backend prometheus grafana
docker compose -p flavorgraph-stress run --build --rm -e SIM_SCENARIO=stress_test -e SIM_QUICK=false -e SIM_LOG_CONSOLE=true sim
```

Генератор показывает текущую ступень нагрузки, число запросов и ошибки.
Grafana доступна по адресу http://localhost:3000, Prometheus — http://localhost:9090.
Если порты заняты, перед запуском укажите другие, например
`export STRESS_POSTGRES_PORT=15432 STRESS_GRAFANA_PORT=13000`.
Внутренние порты контейнеров при этом сохраняются.
В итоговом JSON смотрите `GET /recommendations/{id}` в секциях запросов, ошибок
и задержек, а также `recommendations_with_neighbors`. В Prometheus счётчик
`flavorgraph_profile_refresh_total` показывает успешные индексации, пустые
профили и ошибки фонового обновления. После первых заказов
генератор выбирает запросы рекомендаций среди заказавших клиентов.

Для сравнимого повторного прогона на выделенном стенде очистите индекс после
завершения предыдущего теста. Это удалит только точки FlavorGraph из локального
Qdrant этого Compose-проекта.

```bash
docker compose -p flavorgraph-stress exec backend curl -fsS -X POST \
  'http://qdrant:6333/collections/user_profiles_flavorgraph_binary/points/delete?wait=true' \
  -H 'Content-Type: application/json' -d '{"filter":{"must":[]}}'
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

При первом старте API загружает опубликованные веса FlavorGraph2Vec и
проверяет их контрольные суммы. `FLAVORGRAPH_CACHE_DIR` указывает на постоянный
том в Compose. Знак каждой из 300 координат преобразуется в число `0` для отрицательной
координаты и `1` для нуля или положительной координаты. Пустая история
без известных ингредиентов пропускается. Qdrant хранит координаты как
`uint8` в отдельной коллекции `user_profiles_flavorgraph_binary`.
Расстояние Manhattan для таких координат равно числу несовпадающих битов.
Поле `score` в API показывает долю совпадающих координат от 0 до 1.

Если в базе уже есть заказы, переиндексируйте их из PostgreSQL после
запуска обновлённого бэкенда и перед сравнением рекомендаций:

```bash
docker compose -p flavorgraph-stress exec backend python -m backend.recommendations.profile_update
```

Команда повторно использует идентификаторы пользователей при записи.
Для свежей тестовой базы векторы появляются по мере создания заказов. В тестовом меню каждый ресторан имеет 11 блюд,
их составы возвращаются в поле `ingredients` каталога и меню.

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
