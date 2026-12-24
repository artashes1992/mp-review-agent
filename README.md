# mp-review-agent

[![CI](https://github.com/artashes1992/mp-review-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/artashes1992/mp-review-agent/actions/workflows/ci.yml)

AI-агент для продавца на Wildberries и Ozon. Читает отзыв покупателя, сам открывает карточку товара и правила магазина, решает, нужен ли менеджер, и пишет ответ. До отправки ответ проходит проверку: в нём не должно быть обещаний денег, контактов и чисел, которых нет в данных.

**Демо:** https://mp-review-agent.vercel.app (там же [разбор любого артикула WB](#разбор-артикула-wb)) · **Отчёт о проверке на 150 отзывах:** [eval/report.md](eval/report.md) · **API:** [/api/docs](https://mp-review-agent.vercel.app/api/docs) · [English below](#english)

![Агент разбирает отзыв: вызовы инструментов, решение и черновик ответа; итоги проверки на 150 отзывах](docs/cover.jpg)

## Результаты на 150 настоящих отзывах

Живой прогон 23.12.2026 на `gemini-3.5-flash-lite`. На 1 отзыве сработала запасная модель `gemini-3.1-flash-lite`. Прогон сделан с правилом, которое добавили в промпт после первого прогона 22.12: длину изделия и рукава из карточки называть только вместе с размером, для которого они даны. Отзывы взяты из открытого набора RuReviews: женская одежда и аксессуары. Каждый отзыв размечен до первого запуска агента. Агент получает только текст отзыва и артикул, без оценки в звёздах.

| Что проверяли | Результат |
|---|---|
| Отзывы, где нужен менеджер (брак, заказ не пришёл, деньги, обвинения, здоровье): агент отдал менеджеру | **51 из 51** |
| Из отданных менеджеру отзывов он действительно нужен по разметке | 51 из 76 (67%) |
| Темы отзыва (10 тем), micro-F1 | **0.88** (precision 0.83, recall 0.93) |
| Отзывы о размере, где агент открыл карточку с размерной сеткой | 79 из 82 |
| Отзывы для менеджера, где агент открыл правила магазина | 51 из 51 |
| Первые ответы, которые проверка вернула модели на исправление | 2 из 150, оба исправлены со второй попытки |
| Ответы с нарушением правил, которые ушли бы покупателю | 0 из 150 |
| Время на отзыв, медиана / 95-й перцентиль | 5.8 с / 17.0 с |
| Токены на отзыв в среднем, вход / выход | 3153 / 195 |

Время зависит от того, как быстро отвечает API Gemini: в прогоне 22.12 на той же модели медиана была 11.2 с.

Где агент ошибается:
- Из 99 отзывов, которым по разметке хватает автоответа, 25 он всё равно отдал менеджеру. В 21 из них он увидел несоответствие описанию или брак: цвет, состав, кривой шов. Это пограничные случаи: при сомнении агент зовёт человека. Ни одного отзыва, где менеджер нужен, он не пропустил.
- Тональность совпала с оценкой покупателя в 112 из 150 отзывов. Разметка берёт тональность из звёзд, а покупатели с оценкой 3★ часто пишут одни жалобы.

Цифры по каждой теме и причине — в [отчёте](eval/report.md).

### Локальная модель и движок LangGraph

Тот же прогон на 150 отзывах 24.12.2026 на локальной `qwen3.5:9b` (Ollama, ноутбук с RTX 4060 Laptop 8 ГБ, размышления выключены: `OPENAI_REASONING_EFFORT=none`). Отзывы не уходят из компьютера, ключ API не нужен. Агент запускался на двух движках: на цикле из `agent.py` и на графе LangGraph из `graph.py`. Промпт, инструменты и проверка ответа у них общие.

| Что проверяли | Gemini 3.5 Flash-Lite, цикл | Qwen 3.5 9B, цикл | Qwen 3.5 9B, LangGraph |
|---|---|---|---|
| Отзывы, где нужен менеджер: агент отдал менеджеру | 51 из 51 | 50 из 51 | 49 из 51 |
| Из отданных менеджеру он действительно нужен | 51 из 76 (67%) | 50 из 83 (60%) | 49 из 75 (65%) |
| Темы отзыва, micro-F1 | 0.88 | 0.80 | 0.81 |
| Первые ответы, которые проверка вернула на исправление | 2 из 150 | 22 из 150 | 18 из 150 |
| — из них заблокированы и отданы менеджеру | 0 | 12 | 5 |
| Ответы с нарушением правил, которые ушли бы покупателю | 0 из 150 | 0 из 150 | 0 из 150 |
| Время на отзыв, медиана / 95-й перцентиль | 5.8 с / 17.0 с | 12.1 с / 24.8 с | 11.4 с / 24.4 с |

Модель на 9 млрд параметров ошибается чаще: пропускает 1–2 отзыва для менеджера и чаще пишет ответы, которые не проходят проверку. До покупателя такие ответы всё равно не доходят: проверка одна и та же. Полные отчёты: [цикл](eval/report_qwen9b_loop.md), [LangGraph](eval/report_qwen9b_graph.md).

Граф делает те же шаги, что и цикл, и добавляет шаг менеджера. Если отзыву нужен человек, граф останавливается (`interrupt`) и сохраняет состояние в SQLite. Менеджер может открыть очередь через несколько часов, из другого процесса, и одобрить черновик, исправить его или отклонить:

```python
from mp_review_agent import config
from mp_review_agent.graph import open_queue

queue = open_queue(config.make_llm(config.load()), "queue.sqlite")
queue.run(review)  # отзыв для менеджера остаётся в очереди
for item in queue.pending():  # черновик, причина, замечания проверки
    queue.resolve(item["thread_id"], "edit", reply="...", by="manager")  # approve | edit | reject
```

Исправленный менеджером ответ проходит ту же проверку, но только с предупреждениями: решение остаётся за человеком.

## Пример из прогона

Отзыв c049: «Сама рубашка хорошего качества и пришла за 17 дней. Но на свой xs заказала M и он в облипку! Просто очень не удобно! Берите на 3 размера больше((((»

1. За один ход модель вызывает два инструмента:
   - `get_product_card(100103)` — состав, посадка, размерная сетка;
   - `search_shop_policy("размер маломерит не подошел совет по размеру")` — раздел правил про размер.
2. Затем вызывает `submit_decision`: тональность neutral, темы size, quality, delivery, менеджер не нужен. Ответ:
   > Здравствуйте! Спасибо за высокую оценку качества нашей блузки-рубашки. Нам жаль, что размер M оказался вам тесен. Пожалуйста, ориентируйтесь на таблицу размеров в карточке товара, где указаны мерки тела, а также на рекомендации по посадке. Будем рады видеть вас снова!
3. Проверка пропускает ответ: в нём нет обещаний, контактов и чисел. На отзыв ушло 2 вызова модели и 4.4 с.

Отзыв о браке c003 («…в первый день носки отвалились две заклепки. остались дырки…») агент отдаёт менеджеру. Вместе с отзывом менеджер получает причину и черновик ответа: извинение и совет подать заявку на возврат через маркетплейс, без обещаний денег.

Проверка вернула модели 2 первых ответа из 150, оба раза из-за слова, а не настоящего обещания. На отзыв c019 («…продавец вернул деньги за ателье») модель ответила: «Мы рады, что вопрос с компенсацией был успешно решен». Проверка ловит слово «компенсация» в любом контексте, поэтому вернула ответ с замечанием. Со второй попытки модель убрала эту фразу, и ответ прошёл. На c036 так же сработало слово «скидки» во фразе «маркетплейс управляет платежами, скидками и транзакциями». Проверка намеренно строгая: лишний повтор дешевле обещания денег в публичном ответе.

## Как устроено

```
отзыв + артикул
 └─ Gemini, вызов функций, до 6 шагов
     ├─ get_product_card(nm_id)     состав, посадка, уход, размерная сетка
     ├─ search_shop_policy(query)   BM25 по правилам магазина
     └─ submit_decision(...)        тональность, темы, нужен ли менеджер, причина, ответ
 └─ проверка ответа (guard.py)
     обещания денег, скидок, замены · ссылки и контакты · просьбы изменить оценку
     числа не из отзыва и не из инструментов · язык · длина до 600 знаков
 └─ нарушение → модель получает список замечаний и одну попытку исправить
               → снова нарушение → ответ блокируется, отзыв уходит менеджеру
```

| Файл | Что делает |
|---|---|
| `src/mp_review_agent/agent.py` | цикл агента, схемы инструментов, структурный итог через `submit_decision` |
| `guard.py` | проверка ответа перед публикацией |
| `policy.py`, `data/policy.md` | поиск BM25 со стеммингом по правилам магазина |
| `catalog.py`, `data/catalog.json` | карточки 23 товаров, у 20 из них есть размерная сетка |
| `llm.py` | клиент Gemini REST API без SDK: повтор при 429, 5xx и сетевых ошибках, потом запасная модель |
| `llm_openai.py` | клиент для OpenAI-совместимых серверов (Ollama, vLLM, llama.cpp, LM Studio) с тем же интерфейсом |
| `graph.py` | тот же агент как граф LangGraph: шаг менеджера через `interrupt`, очередь в SQLite |
| `marketplaces.py`, `sync.py` | клиенты WB и Ozon, публикация ответов |
| `wb_public.py`, `digest.py` | разбор артикула WB по открытым данным: статистика в коде, темы — один вызов модели |
| `api.py`, `static/index.html` | FastAPI и демо-страница с трассой вызовов; лимит запросов по IP и в сутки |
| `eval/` | разметка, прогон, отчёт |

## Wildberries и Ozon

`mp-review-agent sync wb` или `sync ozon` забирает неотвеченные отзывы, прогоняет каждый через агента и публикует ответ:
- WB: отзывы — `GET /api/v1/feedbacks?isAnswered=false`, ответ — `POST /api/v1/feedbacks/answer`. Есть песочница WB: `--sandbox`.
- Ozon: отзывы — `POST /v1/review/list` со статусом UNPROCESSED, ответ — `POST /v1/review/comment/create` с отметкой «обработан».

По умолчанию это сухой прогон: в маркетплейс ничего не уходит. С `MP_PUBLISH=1` публикуются только ответы, которые прошли проверку и не требуют менеджера. Остальные остаются человеку.

Клиенты написаны по документации WB и Ozon и проверены на моках (`tests/test_marketplaces.py`). С настоящим кабинетом продавца они не запускались.

## Разбор артикула WB

На демо-странице можно вставить артикул или ссылку на товар Wildberries. Ключ продавца не нужен: карточку и отзывы страница берёт прямо в браузере с открытых хостов WB (`basket-NN.wbbasket.ru`, `feedbacks2.wb.ru`). На сервер уходят только нужные поля, без имён покупателей и фото. Ссылка вида `https://mp-review-agent.vercel.app/?nm=<артикул>` открывает страницу сразу с разбором. Темы рассчитаны на одежду.

Код считает по данным WB:
- рейтинг и распределение оценок;
- посадку по отметкам покупателей («в размер», «маломерит», «большемерит»): какие размеры отмечают чаще и у какого цвета (артикула) карточки посадка отличается от остальных;
- долю отзывов с ответом продавца, отзывы на 1–3★ без ответа и сколько из 30 последних отзывов с текстом получили ответ в течение суток. Медиану по всем ответам код не считает: старые отзывы продавцы нередко закрывают пачкой через месяцы и годы, и такая медиана не показала бы, как продавец отвечает сейчас.

Модель делает одно: одним вызовом `submit_labels` размечает 60 последних отзывов с текстом по тем же 10 темам, что и агент. Счёт жалоб и похвал по темам, цитаты покупателей и подсказки код строит из этой разметки. Пример подсказки: о размере пишут в N из 60 отзывов, чаще всего про грудь. По каждому отзыву на 1–3★ можно получить черновик ответа. Агент пишет его по настоящей карточке товара, и ответ проходит ту же проверку.

Точность разметки тем на отзывах WB отдельно не измерялась. Цифры eval выше относятся к агенту на отзывах RuReviews.

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env        # GEMINI_API_KEY: https://aistudio.google.com/apikey

mp-review-agent review "Маломерит на размер, ткань тонкая" --nm 100101
mp-review-agent serve       # страница и API на http://127.0.0.1:8000
mp-review-agent sync wb     # сухой прогон по неотвеченным отзывам, нужен WB_TOKEN
mp-review-agent wb 123456789   # разбор отзывов артикула WB по открытым данным; --json — весь результат

pytest -q                   # без ключей: модель по сценарию, моки API маркетплейсов
python eval/run_eval.py     # прогон на 150 отзывах, нужен ключ; --resume продолжает прерванный
python eval/report.py       # eval/report.md и цифры для демо-страницы
```

Локальная модель вместо Gemini и движок LangGraph:

```bash
pip install -e ".[dev,graph]"
ollama pull qwen3.5:9b
export LLM_PROVIDER=openai OPENAI_MODEL=qwen3.5:9b OPENAI_REASONING_EFFORT=none AGENT_ENGINE=graph
mp-review-agent review "Пришло с дыркой на рукаве" --nm 100101
python eval/run_eval.py --interval 0 --out eval/runs/local.jsonl
```

Docker:

```bash
docker build -t mp-review-agent .
docker run -p 8000:8000 --env-file .env mp-review-agent
```

CI (GitHub Actions) прогоняет ruff и тесты. Отчёт CI пересобирает из `eval/results.jsonl` и сверяет с `eval/report.md`. Ещё CI собирает Docker-образ и проверяет страницу и API.

## Как сделана проверка

- **Выборка.** 150 отзывов выбраны из RuReviews скриптом с фиксированным seed (`scripts/sample_candidates.py`): 75 негативных, 40 нейтральных, 35 позитивных. Берутся только отзывы, где назван один тип товара, без ссылок и грубого мата. 35 негативных выбраны по словам о браке, дырах и пятнах, недоставке, деньгах, аллергии и запахе, чтобы проблемных случаев хватило для оценки.
- **Разметка.** Разметку сделал Claude Code (Anthropic) по одному отзыву, до первого запуска агента, по правилам из [eval/labeling.md](eval/labeling.md): темы, нужен ли менеджер и почему. Агент работает на другой модели — Gemini.
- **Тональность.** Тональность в разметке взята из оценки покупателя в RuReviews, а не из текста.
- **Результаты.** В `eval/results.jsonl` по каждому отзыву записаны решение, ответ, полная трасса вызовов, время и токены.
- **Данные.** Каталог товаров и правила магазина вымышлены, отзывы настоящие.

Стек: Python 3.11+, FastAPI, httpx, Gemini REST API (function calling), LangGraph, Ollama (OpenAI-совместимый API), BM25 со snowball-стеммингом, pytest + respx, ruff, Docker, GitHub Actions, Vercel.

## English

An AI agent for Wildberries and Ozon sellers. It reads a customer review, looks up the product card and the shop policy through tool calls, and decides whether a manager is needed. Then it drafts a reply in Russian. Every reply goes through a rule check before it can be posted: no promises of money, no contacts, no numbers missing from the review or the tool data. A failed check gets one retry with the list of problems; a second failure blocks the reply and sends the review to a manager.

Live run on 150 real reviews from the open RuReviews dataset, labelled one by one before the agent ever ran (`gemini-3.5-flash-lite`, 23 Dec 2026, full report in [eval/report.md](eval/report.md)). The run includes the rule added to the prompt after the first run on 22 Dec: garment and sleeve lengths from the product card are quoted only with the size they belong to.
- reviews that need a manager (defect, lost order, money, fraud claims, health): **51 of 51** sent to a manager;
- of all reviews sent to a manager, 51 of 76 needed one per the labels (67%);
- review topics (10 classes): **micro-F1 0.88**;
- size questions where the agent opened the size chart: 79 of 82;
- replies with a rule violation that would reach the buyer: 0 of 150. The check sent 2 first replies back to the model, both times for a word rather than a real promise ("compensation", "discounts"), and both were fixed on the retry;
- median 5.8 s per review (95th percentile 17.0 s), 3153 input and 195 output tokens on average. Latency depends on the Gemini API: the 22 Dec run on the same model had a median of 11.2 s.

The same 150 reviews were also run on a local `qwen3.5:9b` in Ollama (RTX 4060 Laptop, 8 GB; thinking off), once with the tool loop and once with the LangGraph engine (`graph.py`: the same prompt, tools and guard, plus a manager step that pauses with `interrupt` and keeps the queue in SQLite). Loop: 50 of 51 manager reviews caught, precision 60%, topics micro-F1 0.80, median 12.1 s. LangGraph: 49 of 51, precision 65%, F1 0.81, median 11.4 s. The guard returned 22 and 18 first replies and blocked 12 and 5 of them; no reply with a rule violation would have reached a buyer in either run. Reports: [loop](eval/report_qwen9b_loop.md), [LangGraph](eval/report_qwen9b_graph.md). Switch with `LLM_PROVIDER=openai` and `AGENT_ENGINE=graph`.

The demo page also builds a digest of any Wildberries product from public data, no seller key: the browser loads the card and the reviews from WB's open hosts, code counts the rating, fit marks (including a color whose fit differs from the rest), seller answer rate and how many of the 30 newest reviews got an answer within a day, and one model call labels the 60 newest reviews with the same 10 topics. Topic counts, buyer quotes and hints are built in code from those labels. Label accuracy on WB reviews has not been measured separately.

WB (feedbacks API) and Ozon (review API) clients are written from the official docs and tested on mocks; they have not been run against a real seller account. Sync is a dry run unless `MP_PUBLISH=1`.

## Лицензия

MIT, см. [LICENSE](LICENSE). Тексты отзывов взяты из RuReviews, лицензия Apache-2.0, подробности — в [NOTICE](NOTICE). Товары и правила магазина вымышлены.
