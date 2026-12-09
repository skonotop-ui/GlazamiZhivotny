# Документация проекта GlazamiZhivotny

Индекс документов и правило чтения. Единый источник статусов —
раздел «Реестр проекта» в [STAGE2.md](STAGE2.md); при расхождении
между файлами верным считается он.

## С чего начать

| Шаг | Документ | Зачем |
|---|---|---|
| 1 | [../README.md](../README.md) | Состав пула, требования к брокеру, установка MT4 |
| 2 | [RISK.md](RISK.md) | Риски, протокол теста, правила пула |
| 3 | [DEPLOYMENT.md](DEPLOYMENT.md) | Чек-лист развёртывания MT4-портфеля |
| 4 | [STAGE2.md](STAGE2.md) | Статус Stage 1/Stage 2 и условия разблокировки |
| 5 | [../AUDIT_CentAccelerator_Pyramid_v110.md](../AUDIT_CentAccelerator_Pyramid_v110.md) | Полный аудит модели пирамиды (отдельный трек, не торговый код) |

## Stage 1 — диагностика брокера

| Документ | Назначение |
|---|---|
| [GET_REPORT.md](GET_REPORT.md) | Как получить `Stage1_Report.txt` на демо-счёте ProCent |
| [Stage1_Report_TEMPLATE.txt](Stage1_Report_TEMPLATE.txt) | Шаблон отчёта для вставки в чат |
| [../tools/validate_stage1.py](../tools/validate_stage1.py) | Fail-closed валидатор отчёта |
| [../MQL5/Scripts/Stage_1_Broker_Diagnostics.mq5](../MQL5/Scripts/Stage_1_Broker_Diagnostics.mq5) | Скрипт сбора фактов (сделок не совершает) |
| [TOOLS_INVENTORY.md](TOOLS_INVENTORY.md) | Инвентаризация инструментов: карта зависимостей, приоритеты, что удалять нельзя |
| [STAGE1_SCHEMA_V126.md](STAGE1_SCHEMA_V126.md) | Проект контракта SCHEMA 2: версия, поля, разделение проверки и допуска (не реализован) |
| [STAGE1_MARGIN_MATH.md](STAGE1_MARGIN_MATH.md) | Математика маржи и Stop Out: условие допуска, единицы, граничные случаи |

Правило: диагностика только собирает факты, валидатор проверяет их,
решение о Stage 1 принимается отдельно. Неизвестные или отсутствующие
данные не могут дать PASS.

## Реестры дефектов

| Документ | Объект |
|---|---|
| [DEFECTS_CentAccelerator_Pyramid.md](DEFECTS_CentAccelerator_Pyramid.md) | MT4-пирамида (отдельный проект, STATIC REVIEW — NOT COMPILE VERIFIED) |

Реестры дефектов диагностического скрипта и валидатора ведутся в
истории PR и в [STAGE2.md](STAGE2.md) (таблица статусов инструментария).

## Аудит модели пирамиды

Исследовательский трек: проверка того, соответствует ли модель риска самому
советнику. Не бэктест, не торговая рекомендация.

| Документ | Назначение |
|---|---|
| [../AUDIT_CentAccelerator_Pyramid_v110.md](../AUDIT_CentAccelerator_Pyramid_v110.md) | полный отчёт: дефекты P-01…P-19, история версий v3 → v3.1.3 |
| [../audit/V313_SUMMARY.md](../audit/V313_SUMMARY.md) | сводка актуальной версии, одна страница |
| [../audit/REPRO.md](../audit/REPRO.md) | как воспроизвести расчёт |
| [../audit/archive/README.md](../audit/archive/README.md) | архив заменённых версий и карта путей |

Статусы трека: v3.1.3 — `NOT INDEPENDENTLY VERIFIED`, денежная калибровка —
`BLOCKED`, EA — `FAIL / NOT TRADEABLE`, торговля — `NOT AUTHORIZED`.

## Термины статусов

Ниже — только **определения** терминов. Сами статусы артефактов живут
исключительно в реестре проекта в [STAGE2.md](STAGE2.md), чтобы не
возникало второго источника истины.

| Статус | Значение |
|---|---|
| `STATIC REVIEW — FAIL` | Найден дефект при чтении кода; запуск не проводился |
| `FIXED — PENDING RE-AUDIT` | Дефект исправлен, независимая проверка ещё не выполнена |
| `NOT COMPILE VERIFIED` | Компиляция в MetaEditor не подтверждена |
| `NOT VERIFIED` | Данные/инструмент не подтверждены фактами |
| `BLOCKED` | Действие запрещено до выполнения условий |
| `NOT AUTHORIZED` | Запуск/торговля не разрешены |

Слова `READY` и `VERIFIED` не используются для неподтверждённых
инструментов и серверных параметров.

## Проверка кода

```bash
python3 -m unittest discover -s tests -v      # тесты валидатора
python3 -m py_compile tools/*.py              # синтаксис инструментов
```

CI: `.github/workflows/tests.yml` — запускает эти проверки на каждый push.
