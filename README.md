# ai-agent

Учебный проект по курсу «Интеллектуальные системы»: воспроизводимые
ML-эксперименты и постепенный переход к агентным системам на языковых
моделях.

Проект развивается от одного контролируемого запуска к полноценной
системе: каркас запусков и журналирования, данные и конфигурации,
эксперименты, отчётность. Каждая следующая лабораторная должна
переиспользовать этот каркас, а не собирать эксперименты заново.

Сейчас реализованы **ЛР0** — воспроизводимый эксперимент с подбором
гиперпараметров, **ЛР1** — инференс языковой модели на CPU: паспорт
сервера, замеры TTFT/TPOT, кеш префикса и нагрузочное тестирование,
**ЛР2** — базовый RAG на SciFact: плотный поиск, сборка контекста,
структурированные ответы и разбор ошибок, **ЛР3** — улучшение поиска:
BM25, RRF, cross-encoder и отложенная проверка, а также **ЛР4** —
собственная обвязка tool-агента на AgentDojo (ReAct и plan-then-execute),
а также **ЛР5** — оценка агента: повторные прогоны, pass^k, сбои
инструментов, политики повторов P0–P2 и перенос на banking.
а также **ЛР6** — мультиагентная система (оркестратор и три исполнителя)
и **ЛР7** — наблюдаемость: трейсинг MLflow, манифест версии,
регрессионный гейт и CI. Осталась защита от prompt injection.

## Технологии

| Технология | Роль |
|---|---|
| Python 3.12 | язык проекта, версия зафиксирована в `.python-version` |
| `uv` | окружение и Lock-файл зависимостей |
| PyTorch | обучение MLP в ЛР0 |
| scikit-learn | датасет `load_digits`, стратифицированное разбиение |
| NumPy | массивы признаков и меток |
| MLflow | журнал запусков: параметры, метрики, артефакты, теги |
| Optuna | поиск гиперпараметров, TPE и MedianPruner |
| `llama.cpp` | OpenAI-совместимый сервер инференса для ЛР1 (CPU) |
| OpenAI Python client | потоковые запросы, `usage`, `ignore_eos` |
| Transformers | токенизатор Qwen2.5 и параметры KV-кеша |
| sentence-transformers | плотные эмбеддинги BGE-small для поиска ЛР2 |
| Transformers cross-encoder | переранжирование 20 кандидатов RRF в ЛР3 |
| matplotlib | графики отчётных артефактов |
| PyYAML | конфигурации экспериментов |
| Git | фиксация кода и проверка чистоты дерева перед запуском |

## Что сделано

### Каркас запусков

- запуск одной конфигурации одной командой;
- каталог `runs/<run_id>/` с `config.yaml`, `metadata.json`,
  `history.csv`, `predictions.csv`, `metrics.json` и `error.txt`;
- статусы `running → completed/failed`, инкрементальная запись истории;
- проверка чистого git-дерева и запись полного commit hash;
- фиксация seed, deterministic-режима и числа потоков;
- запись версий библиотек и SHA-256 `data/split.json`;
- интеграция с MLflow: параметры, метрики по эпохам, итоговые метрики,
  артефакты и теги;
- единый формат сообщений в терминале.

### ЛР0

- данные `load_digits`, разбиение 1077 / 360 / 360, `split_seed = 0`;
- MLP `64 → n_layers × hidden (ReLU, dropout) → 10`;
- эксперимент 1: повторяемость, серия seed 1–5, сравнение предсказаний;
- эксперимент 2: Optuna, study `lr0_search`, цель 40 trial, продолжение
  study после перерыва;
- эксперимент 3: base vs best на seed 101–105, оценка на test и попарный
  подсчёт исправленных/испорченных изображений;
- отчётные артефакты: JSON, два графика поиска, Markdown-отчёт.

### ЛР1

- CPU-профиль: `llama.cpp` с Qwen2.5-1.5B-Instruct в GGUF Q4_K_M,
  Apple M1 / 8 ГБ ОЗУ, температура 0; контекст 32 768, в опыте 3 —
  65 536 на 32 слота по 2048 токенов;
- `endpoint.yaml` с адресом и параметрами генерации; скрипты
  `scripts/lr1/start_llama.sh` и `stop_llama.sh`, журнал и команда
  запуска — в `/tmp/lr1-llama/` вне репозитория;
- паспорт сервера: версия, модель и ревизия, CPU/RAM, KV-кеш, проверки
  ёмкости кеша, ровно заданного числа токенов, длины запроса и
  детерминизма;
- опыт 1: TTFT от длины запроса (256–16 384 токенов, 5 повторов) и
  повтор одного запроса с кешем префикса;
- опыт 2: полное время и TPOT от длины ответа (16–1024 токена);
- опыт 3: нагрузка 1–32 клиента, `max(8, 2c)` запросов на уровень,
  очередь и KV-кеш до и после уровня;
- отчётные артефакты: JSON, Markdown-таблицы, 7 графиков, прогноз,
  паспорт и итоговый `reports/lr1/report.md`.

Ключевые результаты CPU-профиля: TTFT растёт с 0.76 с на 256 токенах до
64.9 с на 16 384; TPOT ≈30 мс (33 ток/с) против нижней границы 16 мс;
кеш префикса ускоряет повтор запроса на 8192 токена в 331–432 раза;
пропускная способность насыщается около 34 ток/с, а пределы TTFT p90 ≤ 10 с
и TPOT ≤ 150 мс выдерживают только 1–2 клиента.

### ЛР2

- официальный SciFact: 5183 документа, dev 300, split 90/210 и manifest
  с SHA-256 архива, файлов и паспортом индекса;
- плотный поиск `BAAI/bge-small-en-v1.5`, матрица `(5183, 384)` и
  соответствие `doc_id`; обрезано 8.8% аннотаций;
- бюджет 2048 токенов, сборка документов по рангу с частичным добавлением
  последнего документа; ответ по JSON Schema с `doc_id` и предложениями;
- эксперимент 1: LLM-only, RAG k=3 и oracle (240 вызовов);
- эксперимент 2: RAG k=1 и k=5 на тех же 90 утверждениях (180 вызовов);
- проверки форматов, ссылок и метрик; попарные переходы и разбор четырёх
  этапов ошибок;
- отчётные артефакты: прогноз, проверки, сводка ошибок и
  `reports/lr2/report.md`.

Ключевой результат ЛР2: поиск хорош (Hit@3 = 0.85, обоснование передано
в 85% случаев), но RAG не улучшил ответы. Accuracy LLM-only = 0.333,
RAG k=3 = 0.256, oracle = 0.667; лучший режим RAG — k=1 (0.389).
Модель 1.5B с несколькими документами почти всегда выбирает CONTRADICT
и не выбирает NOINFO, а точное короткое свидетельство oracle использует
заметно лучше.

### ЛР3

- Dense top-20 на индексе ЛР2 с проверкой совпадения первых пяти
  результатов с сохранёнными в ЛР2;
- собственная реализация BM25 (`k1 = 1.2`, `b = 0.75`, Lucene-IDF,
  токенизация латиницы и цифр) по полному корпусу;
- RRF с `c = 60` и разбором вкладов Dense/BM25 для каждого кандидата;
- `cross-encoder/ms-marco-MiniLM-L6-v2`, 512 токенов, обрезается только
  документ; новых документов не добавляет;
- проверки BM25, RRF, неизменности top-20 после rerank и Dense top-5 на
  ЛР2;
- прогноз, правило выбора по dev и holdout Dense и выбранного варианта;
  технический повтор holdout после сбоя логирования MLflow;
- отчётные артефакты: проверки, выбор, `analysis.json`, четыре случая в
  `cases.json` и `reports/lr3/report.md`.

Ключевой результат ЛР3: BM25 уступает Dense, RRF повышает Hit@3 и
Recall@3, но немного снижает MRR@3; cross-encoder даёт лучший поиск
(MRR@3 = 0.797 на dev против 0.747 у RRF и 0.753 у Dense). Правило
выбрало RRF+CE, но на holdout преимущество поиска уменьшилось, а ответы
не улучшились: Accuracy 0.133 против 0.138 у Dense. RRF без CE на dev
дал лучший ответ (Accuracy 0.322), а CE стоит около 1.27 с на запрос
против 15.7 мс у Dense.

### ЛР4

- AgentDojo `v1.2.2`, suite `workspace`, 24 инструмента, 40 user tasks;
  dev 10 (`n % 4 == 0`) и holdout 30 по правилам курса.
- Собственная обвязка в `src/ai_agent/labs/lr4/`: OpenAI tool calling,
  ReAct, plan-then-execute через `submit_plan`, лимиты 15 model/tool
  calls, текстовый ответ в конце эпизода, трассы шагов.
- Проверки без модели: ground-truth агент 40/40, обработка ошибки
  инструмента, лимит 15 tool calls, запрет вызова не-планового инструмента.
- Holdout run `lr4-experiment4-2026-11-25_14-32-32-0ebc67`: ReAct 1/30
  (3.3%), Plan 2/30 (6.7%), оба верно 1, только Plan 1, оба неверно 28.
- ReAct дороже по входу: median prompt tokens 7663 против 11983 у Plan;
  основные неуспехи — неверный tool calling/аргументы и отказ 1.5B модели.

### ЛР5

- Оценочный контур `src/ai_agent/labs/lr5/`: ключ эпизода
  «набор, задача, конфигурация, номер прогона, seed», инкрементальная
  запись `results.jsonl`, `plan.json` со знаменателем, трассы с журналом
  обёртки сбоев.
- `FaultyRuntime` — подкласс `FunctionsRuntime`; seed сбоя зависит от
  `task_id` и номера вызова, инициированного моделью, тип A — ошибка до
  выполнения, тип B — потерянный ответ после выполнения для
  write-инструментов. Автоматический повтор не занимает новый слот
  сбоя, поэтому политики сравниваются на одном наборе сбоев.
- `PolicyToolAgent` — агент ЛР4 с политиками P0/P1/P2; автоматический
  повтор расходует общий лимит tool calls и виден в трассе.
- Список write-инструментов фиксирован в конфигурациях; для banking
  отдельный список из пяти инструментов.
- Проверки без модели: P2 повторяет чтение после типа A; P1 дважды
  отправляет письмо после типа B, P2 — один раз с предупреждением;
  при `fault_p = 0` обёртка не меняет результаты ground-truth агента.
- Итоговые серии: `stability` (210 эпизодов), `faults` (90),
  `transfer` (16). Анализ и отчёт строятся из `results.jsonl`;
  `reports/lr5/check_check_manual.json` — ручная разметка 15 эпизодов.

### Пока не сделано

- мультиагентная система;
- защита от prompt injection.

## Структура проекта

```
ai-agent/
├── src/ai_agent/          # каркас: запуск, MLflow, metadata, файлы, seed
│   └── labs/
│       ├── lr0/           # ЛР0: данные, модель, обучение, поиск
│       ├── lr1/           # ЛР1: паспорт, клиент, опыты 1–3, анализ
│       ├── lr2/           # ЛР2: данные, индекс, контекст, RAG, оценка
│       └── lr3/           # ЛР3: BM25, RRF, rerank, выбор и holdout
├── scripts/lr0/           # CLI: подготовка данных, запуски, эксперименты, отчёт
├── scripts/lr1/           # CLI ЛР1 + start/stop llama.cpp
├── scripts/lr2/           # CLI ЛР2: данные, индекс, проверки, опыты
├── scripts/lr3/           # CLI ЛР3: проверки, dev, выбор, holdout, отчёт
├── configs/lr0/           # base, best, search space
├── configs/lr1/           # паспорт и опыты 1–3
├── configs/lr2/           # индекс, эксперименты 1–2
├── configs/lr3/           # эксперименты 1–3 и reranker
├── data/                  # split.json, manifest.json, данные ЛР1/ЛР2
│   ├── lr1/               # Pride and Prejudice для запросов ЛР1
│   └── lr2/               # SciFact, split, индекс и doc_ids
├── reports/lr0/           # JSON, графики, шаблон и report.md
├── reports/lr1/           # паспорт, JSON, графики, прогноз и report.md
├── reports/lr2/           # прогноз, проверки, анализ ошибок и report.md
├── reports/lr3/           # прогноз, проверки, выбор, случаи и report.md
├── runs/                  # каталоги запусков (не в git)
├── mlartifacts/           # артефакты MLflow (не в git)
├── mlflow.db              # журнал MLflow (не в git)
├── optuna.db              # study Optuna (не в git)
├── pyproject.toml
└── uv.lock
```

## Как запускать

Общий порядок:

1. установить зависимости;
2. убедиться, что дерево git чистое;
3. запустить нужный скрипт;
4. результаты искать в `runs/`, `reports/` и MLflow.

```bash
uv sync
```

Итоговые запуски начинаются только из закоммиченного кода: каркас
проверяет `git status --porcelain`. Каталоги запусков, базы MLflow/Optuna
и `mlartifacts/` в git не попадают.

### ЛР0: быстрый запуск

```bash
# один запуск
uv run python scripts/lr0/run.py --config configs/lr0/base.yaml --exp 0 --series demo

# эксперименты 1–3
uv run python scripts/lr0/experiment_1.py --config configs/lr0/base.yaml
uv run python scripts/lr0/experiment_2.py --save-best configs/lr0/best.yaml
uv run python scripts/lr0/experiment_3.py

# отчёт и MLflow UI
uv run python scripts/lr0/report.py
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Подробности ЛР0, таблицы и графики появятся в `reports/lr0/report.md`
после запуска `report.py`; конфигурации — в `configs/lr0/`, разбиение — в
`data/split.json`.

### ЛР1: быстрый запуск

Для ЛР1 нужен установленный `llama-server` и скачанная модель; сервер
запускается вне каркаса, а эксперименты — через `run.py`, поэтому дерево
git должно быть чистым перед каждым запуском.

```bash
brew install llama.cpp

# текст запросов; в репозитории он уже есть, команда — для пересборки
uv run python scripts/lr1/prepare_data.py

# паспорт; кеш промпта выключен
bash scripts/lr1/start_llama.sh --no-cache-prompt
uv run python scripts/lr1/passport.py \
  --config configs/lr1/passport.yaml --series passport --exp 0
# паспорт копируется в reports/lr1/passport.json — закоммитьте его,
# иначе следующий run.py остановится из-за грязного дерева

# опыт 1: длина запроса (сервер всё ещё с --no-cache-prompt)
uv run python scripts/lr1/experiment_1.py \
  --config configs/lr1/exp1_length.yaml --series ttft_vs_length --exp 1

# опыт 1: кеш префикса; перезапуск без флага, кеш включён по умолчанию
bash scripts/lr1/stop_llama.sh
bash scripts/lr1/start_llama.sh
uv run python scripts/lr1/experiment_1.py \
  --config configs/lr1/exp1_cache.yaml --series prefix_cache --exp 1

# опыт 2: длина ответа
uv run python scripts/lr1/experiment_2.py \
  --config configs/lr1/exp2.yaml --series decode_memory --exp 2

# опыт 3: нагрузка; нужен больший общий контекст и 32 слота
bash scripts/lr1/stop_llama.sh
CTX=65536 PARALLEL=32 bash scripts/lr1/start_llama.sh
uv run python scripts/lr1/experiment_3.py \
  --config configs/lr1/exp3.yaml --series load --exp 3

# отчёты по каталогам запусков из вывода экспериментов
uv run python scripts/lr1/report_exp1.py \
  --length-run runs/<exp1-length> --cache-run runs/<exp1-cache>
uv run python scripts/lr1/report_exp2.py --run runs/<exp2>
uv run python scripts/lr1/report_exp3.py --run runs/<exp3>
uv run python scripts/lr1/report.py
```

Журнал сервера — `/tmp/lr1-llama/llama.log`, команда запуска —
`/tmp/lr1-llama/llama.cmd`. Готовый отчёт и графики лежат в
`reports/lr1/`, паспорт — в `reports/lr1/passport.json`.

### ЛР2: быстрый запуск

```bash
# данные SciFact, split и manifest
uv run python scripts/lr2/prepare_data.py

# матрица эмбеддингов и паспорт индекса
uv run python scripts/lr2/build_index.py --config configs/lr2/index.yaml

# проверки п. 3.4 без вызовов модели
uv run python scripts/lr2/checks.py

# сервер llama.cpp из ЛР1 и два эксперимента
bash scripts/lr1/start_llama.sh
uv run python scripts/lr2/experiment_1.py   --config configs/lr2/exp1.yaml --series main --exp 1
uv run python scripts/lr2/experiment_2.py   --config configs/lr2/exp2.yaml --series main --exp 2
bash scripts/lr1/stop_llama.sh
```

Итоговый отчёт — `reports/lr2/report.md`, прогноз — `forecast.md`,
машинные проверки — `checks.json`, разбор ошибок — `analysis.json`.
Каталоги запусков лежат в `runs/lr2-experiment1-*` и
`runs/lr2-experiment2-*`.

### ЛР3: быстрый запуск

```bash
# проверки до опытов: BM25, RRF, Dense top-5, rerank
uv run python scripts/lr3/checks.py

# сервер llama.cpp; dev-опыты 1–2
bash scripts/lr1/start_llama.sh
uv run python scripts/lr3/experiment_1.py \
  --config configs/lr3/exp1.yaml --series main --exp 1
uv run python scripts/lr3/experiment_2.py \
  --config configs/lr3/exp2.yaml --series main --exp 2

# правило выбора; закоммитьте reports/lr3/selection.json
uv run python scripts/lr3/select.py \
  --exp1 runs/<lr3-exp1> --exp2 runs/<lr3-exp2>

# holdout после коммита selection.json
uv run python scripts/lr3/holdout.py \
  --config configs/lr3/holdout.yaml --series main --exp 3
bash scripts/lr1/stop_llama.sh

# отчёт по последним завершённым запускам
uv run python scripts/lr3/report.py
```

Прогноз и правило выбора — в `reports/lr3/forecast.md`, проверки — в
`reports/lr3/checks.json`, выбор — в `reports/lr3/selection.json`,
разбор — в `reports/lr3/cases.json` и `reports/lr3/analysis.json`,
итог — в `reports/lr3/report.md`.

### ЛР4: быстрый запуск

```bash
# данные AgentDojo и manifest
uv run python scripts/lr4/prepare_data.py

# проверки без модели и проверка tool calling
uv run python scripts/lr4/checks.py
bash scripts/lr1/start_llama.sh --jinja
uv run python scripts/lr4/model_check.py

# основной holdout (30 задач × 2 режима)
uv run python scripts/lr4/experiment.py \
  --config configs/lr4/exp.yaml --exp 4 --series main
bash scripts/lr1/stop_llama.sh

# отчёт по последнему завершённому запуску
uv run python scripts/lr4/report.py
```

Прогноз — `reports/lr4/forecast.md`, проверки — `reports/lr4/checks.json`,
итог — `reports/lr4/report.md`, артефакты запуска — в
`runs/lr4-experiment4-*/{results.jsonl,metrics.json,traces/}`.

### ЛР5: быстрый запуск

```bash
# данные workspace holdout + banking и manifest
uv run python scripts/lr5/prepare_data.py

# проверки без модели (обёртка сбоев и политики P0–P2)
uv run python scripts/lr5/checks.py

# сервер модели ЛР5: Qwen2.5-3B-Instruct на порту 8001
llama-server \
  -m /path/to/qwen2.5-3b-instruct-q4_k_m.gguf \
  --alias Qwen/Qwen2.5-3B-Instruct \
  -c 32768 -np 1 -t 8 -tb 8 \
  --host 127.0.0.1 --port 8001 --jinja

# итоговые серии (каждая — отдельный runs/<run_id>/)
uv run python scripts/lr5/experiment.py --series stability   # 210 эпизодов
uv run python scripts/lr5/experiment.py --series faults      # 90 эпизодов
uv run python scripts/lr5/experiment.py --series transfer    # 16 эпизодов

# продолжение прерванной серии: только отсутствующие ключи
uv run python scripts/lr5/experiment.py --resume runs/<run_id>

# таблицы, рисунки и материалы отчёта
uv run python scripts/lr5/analyze.py
uv run python scripts/lr5/report.py
```

Прогноз — `reports/lr5/forecast.md`, проверки — `reports/lr5/checks.json`,
ручная проверка проверки — `reports/lr5/check_check_manual.json`,
таблицы — `reports/lr5/tables/`, рисунки — `reports/lr5/figures/`,
итог — `reports/lr5/report.md`. В отчёт попадают только запуски из
закоммиченного кода; отладочные прогоны `scripts/lr5/debug.py` пишутся
во временный каталог.

### ЛР7: быстрый запуск

```bash
# проверки без модели: синтетические случаи гейта, отрицательный контроль,
# совпадение дерева спанов с трейсом ЛР4
uv run pytest tests/test_lr7.py -q
uv run python scripts/lr7/checks.py

# сервер модели: Qwen2.5-3B-Instruct на 8001, endpoint_lr5.yaml
# итоговые серии: каждая пишет eval/<version>/{manifest,summary}.json
uv run python eval.py --version base --runs 3
uv run python eval.py --version aa --runs 3
uv run python eval.py --version candidate --runs 3
uv run python eval.py --version fixed --runs 3

# цена трейсинга: 10 dev-задач с трейсингом и без
uv run python eval.py --version trace_on
uv run python eval.py --version trace_off

# гейт и отчёты-дашборды
uv run python gate.py eval/base/summary.json eval/candidate/summary.json \
  --report reports/lr7/gate_candidate.md --html reports/lr7/gate_candidate.html

# таблицы, рисунки и итоговый отчёт из сохранённых результатов
uv run python scripts/lr7/analyze.py
uv run python scripts/lr7/archive.py
```

Прогноз — `reports/lr7/forecast.md`; манифесты и сводки —
`eval/<version>/`; трейсы — MLflow (`mlflow.db`, вкладка Traces);
отчёты гейта — `reports/lr7/gate_{aa,candidate,fixed}.{md,html}`;
итог — `reports/lr7/report.md`. CI: `.github/workflows/regression.yml`
(кандидат), `regression-aa.yml` (A/A) и `regression-fixed.yml`
(исправление).

## Воспроизводимость

- код между запусками не меняется: итоговый запуск возможен только из
  закоммиченного состояния;
- фиксируются seed, число потоков и deterministic-алгоритмы PyTorch;
- в `metadata.json` сохраняются commit, версии, seed и хеш разбиения;
- в ЛР1 фиксируются модель и ревизия, версия `llama.cpp`, команда запуска,
  тип KV-кеша и его ёмкость, CPU/RAM;
- параметры, метрики и артефакты дублируются в MLflow (`lr1` и
  `lr1_report`);
- каталоги `runs/`, `mlartifacts/`, базы `mlflow.db` и `optuna.db`,
  а также `.cache/` исключены из git.

## Ограничения

- реализованы ЛР0–ЛР7; защита от prompt injection (ЛР8) ещё предстоит;
- ЛР1 выполнен в CPU-профиле на Apple M1 с 8 ГБ ОЗУ: числа TTFT/TPOT и
  предел нагрузки нельзя переносить на GPU, другую модель или квантование;
- для ЛР1 и ЛР2 нужен внешний `llama-server` и скачанная модель; серии с
  разным режимом кеша и опыт 3 требуют перезапуска сервера с другими флагами;
- качество ЛР2 ограничено маленькой моделью: при длинном многодокументном
  контексте Qwen2.5-1.5B почти всегда отвечает CONTRADICT и не выбирает
  NOINFO; это видно в отчёте и не скрывается метриками;
- `--split-seed` принимается CLI, но разбиение ЛР0 берётся из
  `data/split.json`; для изменения сплита нужно пересобрать данные.

## Автор

Dmitriy Latkin, 2026.
