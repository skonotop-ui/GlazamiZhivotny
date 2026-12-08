# Stage 1 → Stage 2: RoboForex ProCent MT5

> **Статус: Stage 1 — CONDITIONAL PASS, Stage 2 — BLOCKED.**
> Код Stage 2 собран, но калибровка `.set` и торговые запуски заблокированы,
> пока не получен фактический `Stage1_Report.txt`. Значения не выдумываются.
> Шаблон для вставки: `docs/Stage1_Report_TEMPLATE.txt`.
> Проверка отчёта: `python3 tools/validate_stage1.py Stage1_Report.txt`.

### Реестр проекта (контрольная точка)

| Элемент                  | Статус           |
|--------------------------|------------------|
| Stage 1                  | CONDITIONAL PASS |
| Stage 2                  | BLOCKED          |
| Stage1_Report.txt        | NOT RECEIVED     |
| Диагностический советник | NOT VERIFIED     |
| Серверные параметры      | NOT VERIFIED     |
| Калибровка .set          | BLOCKED          |
| Торговые запуски         | NOT AUTHORIZED   |

Диагностический скрипт присутствует в репозитории как исходный код
(`MQL5/Scripts/Stage_1_Broker_Diagnostics.mq5`), но его компиляция
и запуск на сервере RoboForex не подтверждены — статус NOT VERIFIED.
Наличие шаблона отчёта не означает выполнение диагностики.

### Статус инструментария (скорректировано)

| Артефакт | Подтверждённое состояние |
|----------|--------------------------|
| Stage_1_Broker_Diagnostics.mq5 v1.10 | STATIC REVIEW — FAIL |
| Stage_1_Broker_Diagnostics.mq5 v1.20 | STATIC REVIEW — FAIL (остаточные DEF-02/05/06/07/08/10) |
| Stage_1_Broker_Diagnostics.mq5 v1.21 | STATIC REVIEW — FAIL (DEF-12 + остаточные) |
| Stage_1_Broker_Diagnostics.mq5 v1.22 | STATIC REVIEW — FAIL (DEF-14, DEF-15) |
| Stage_1_Broker_Diagnostics.mq5 v1.23 | STATIC REVIEW — FAIL (DEF-18 + остаточные) |
| Stage_1_Broker_Diagnostics.mq5 v1.24 | STATIC REVIEW — FAIL (DEF-22..DEF-26) |
| Stage_1_Broker_Diagnostics.mq5 v1.25 | STATIC REVIEW — FAIL (DEF-30; DEF-27–DEF-29 в валидаторе) |
| validate_stage1.py v1.20 | STATIC REVIEW — FAIL (VAL-01–VAL-06) |
| validate_stage1.py v1.21 | STATIC REVIEW — FAIL (VAL-07–VAL-11) |
| validate_stage1.py v1.22 | STATIC REVIEW — FAIL (DEF-13, DEF-16, DEF-17) |
| validate_stage1.py v1.23 | STATIC REVIEW — FAIL (DEF-13 FIXED; остаточные DEF-16, DEF-17) |
| validate_stage1.py v1.24 | STATIC REVIEW — FAIL (DEF-22, DEF-23) |
| validate_stage1.py v1.25 | STATIC REVIEW — FAIL (DEF-27, DEF-28, DEF-29) |
| Шаблоны и инструкции | NOT VERIFIED |
| Автотесты валидатора (`tests/`) | 15/15 локально — NOT INDEPENDENTLY VERIFIED |
| CI-прогон (`.github/workflows/tests.yml`) | Python-тесты: SUCCESS — актуальный статус в GitHub Actions (по head-коммиту) |
| Реестр дефектов CentAccelerator_Pyramid.mq4 | STATIC REVIEW — NOT COMPILE VERIFIED |

v1.20: диагностика только собирает факты (вердикт убран), добавлены
`ACCOUNT_MARGIN_SO_MODE`, `ACCOUNT_LOGIN`, `TRADE_MODE`,
`SYMBOL_TRADE_EXEMODE`, значения в валюте счёта без предположения «cents»,
полный список символов портфеля, filling на каждый символ, явные
NOT COLLECTED с кодами ошибок. Валидатор v1.20 fail-closed: отсутствующие
данные = BLOCKED, риск считается строго внутри блока своего символа.
Статус PASS требует повторного независимого аудита влитой версии.

Обсуждение или согласование названия файла не подтверждает его фактическое
создание, наличие в репозитории или готовность к запуску. До получения
реальных файлов инструментов либо фактического `Stage1_Report.txt`
статусы `READY` для неподтверждённых инструментов и `VERIFIED` для
серверных параметров не используются.

### Условие разблокировки Stage 2

Фактический `Stage1_Report.txt` с данными: Margin Mode и Stop Out;
Filling Modes Bitmask и Execution Mode; `SYMBOL_VOLUME_MIN/STEP`;
Contract Size, Tick Size, Tick Value; денежный убыток минимального лота
XAUUSD при заданном SL; результаты `OrderCalcMargin()` и `OrderCalcProfit()`.
После получения — независимый аудит (полнота, согласованность, пересчёт
риска, ошибки диагностики) и решение PASS / CONDITIONAL PASS / FAIL.
До фактических данных Stage 2 остаётся заблокированным.

## Stage 1 — диагностика (что делает скрипт)

`MQL5/Scripts/Stage_1_Broker_Diagnostics.mq5` — только сбор фактов, сделок
не совершает и вердикт не выносит. Вердикт формирует `tools/validate_stage1.py`
(строгий fail-closed), решение о разблокировке Stage 2 принимается отдельно.

Порядок: скопировать скрипт на Windows-VPS/десктоп, скомпилировать в
MetaEditor, запустить на графике центового счёта ProCent, взять
`MQL5/Files/Stage1_Report.txt`. Компиляция и запуск — NOT VERIFIED:
в песочнице нет MetaEditor, подтверждение возможно только на VPS.

## Stage 2 — BLOCKED

> Разделы о готовности советников Stage 2, порядке запуска, режимах
> Hedging/Netting и параметрах пресетов удалены: они опирались на
> неподтверждённые серверные данные. Код Stage 2 в репозитории не является
> разрешением к запуску.

## Установка Stage 2 — BLOCKED

> Калибровка `.set` и торговые запуски запрещены до фактического
> `Stage1_Report.txt` и успешного аудита. Инструкции по установке не
> публикуются до разблокировки.

## Открытые вопросы для утверждения Stage 1

- [ ] Margin Mode из отчёта (Hedging/Netting)?
- [ ] Filling bitmask и Execution Mode по каждому символу?
- [ ] XAUUSD: денежный убыток мин. лота при SL 200 п. (OrderCalcProfit)?
- [ ] Реальные имена символов с суффиксами (если скрипт нашёл `EURUSD.pro` и т.п.)?
