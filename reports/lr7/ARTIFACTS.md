# Артефакты ЛР7

Архив: `reports/lr7/artifacts/lr7-artifacts.tar.gz`
Размер: 8.0 МиБ
SHA-256: `be6f41133869d9096b25de5b39d85084f5144f93a54599e539394db63ebd060e`
Создан: 2026-12-12_16-30-42

Содержимое:

- `runs/lr7-experiment1-2026-12-11_19-26-22-66eabc`
- `runs/lr7-experiment2-2026-12-12_14-57-47-90e4e7`
- `runs/lr7-experiment3-2026-12-12_15-32-17-124932`
- `runs/lr7-experiment4-2026-12-12_15-56-12-bc2714`
- `runs/lr7-experiment5-2026-12-11_19-18-05-445ad7`
- `runs/lr7-experiment6-2026-12-11_19-20-56-c5aedf`
- `mlflow.db`
- `mlartifacts`

Каталог `reports/lr7/artifacts/` исключён из git: архив большой, его сдают отдельно или по ссылке. Все числа отчёта пересчитываются из `eval/*/summary.json` и `runs/*/results.jsonl`.

В `mlflow.db` могли остаться совпадающие trace_id разных серий (общий PRNG до фикса); первичными считаются полные JSON-трейсы в `runs/*/traces/`, они уникальны и содержат шаги, вызовы и результаты инструментов.
