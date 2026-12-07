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
| Stage_1_Broker_Diagnostics.mq5 v1.22 | FIXED — PENDING RE-AUDIT, NOT COMPILE VERIFIED |
| validate_stage1.py v1.20 | STATIC REVIEW — FAIL (VAL-01–VAL-06) |
| validate_stage1.py v1.21 | STATIC REVIEW — FAIL (VAL-07–VAL-11) |
| validate_stage1.py v1.22 | FIXED (strict fail-closed) — PENDING RE-AUDIT |
| Шаблоны и инструкции | NOT VERIFIED |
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

`MQL5/Scripts/Stage_1_Broker_Diagnostics.mq5` — не торгует. Запуск:
скопировать в `MQL5/Scripts/`, скомпилировать, перетащить на любой график
центового счёта, нажать «Старт». Отчёт: `MQL5/Files/Stage1_Report.txt`.

Исправления относительно исходной версии:
- `StringTrimLeft/Right` теперь присваиваются (в MQL5 они возвращают
  строку, исходная версия молча не обрезала пробелы);
- `FILE_UTF8` вместо `FILE_ANSI` — кириллица в отчёте не побьётся;
- поиск символа с суффиксом брокера (`EURUSD.pro`, `EURUSDm` и т.п.) —
  RoboForex часто даёт имена с суффиксами, точное `EURUSD` может не найтись;
- блок вердикта `[3. STAGE 1 VERDICT]` в конце отчёта.

## Как читать отчёт (три критичных поля)

| Поле | Что означает | Действие |
|------|--------------|----------|
| **Margin Mode** | Hedging или Netting | EA-01 (пирамида) и EA-02 (сетка) требуют **Hedging** — на Netting они не запустятся (в коде `INIT_FAILED` с понятным сообщением). EA-03/EA-04 (одна позиция) работают на обоих. |
| **Filling Modes Bitmask** | 1=FOK, 2=IOC, 3=оба | Ручная настройка не нужна: все MT5-советники вызывают `trade.SetTypeFillingBySymbol(_Symbol)` — режим берётся из спецификации символа. |
| **Loss on MinLot … XAUUSD** | Убыток в валюте счёта при SL 200 п. на мин. лоте | На золоте (point=0.01, контракт 100 oz) 200 пунктов = $2.00 на 0.01 лота = **200 единиц валюты счёта** — лимит 5 там недостижим в принципе. Для XAUUSD используйте пресет `XAUUSD_Pulse.set`: `UseRiskLot=true`, SL 50 п., `RiskPercent=5.0`. |

## Stage 2 — что собрано

MT5-портфель в `MQL5/Experts/` (все на `CTrade`, без `OrderSend`):

| Файл | Счёт | Hedging/Netting |
|------|------|-----------------|
| `CentAccelerator_Pyramid.mq5` | 1 — тренд | Только Hedging |
| `CentGrid_MeanReversion.mq5` | 2 — флэт | Только Hedging |
| `CentNightScalper.mq5` | 3 — ночь | Оба |
| `CentPulse_Breakout.mq5` | 4 — импульс | Оба |
| `PortfolioController.mq5` | рубильник | Оба |

Ключевые отличия от MT4-версии:
- позиции вместо ордеров (`PositionsTotal`, `PositionGetTicket`);
- индикаторы через хендлы (`iMA/iRSI/iATR` + `CopyBuffer`);
- лот по риску через `OrderCalcProfit` (EA-03, EA-04) — честный расчёт
  в центах счёта, а не «пункты × догадка»;
- `trade.SetTypeFillingBySymbol()` — нет ошибки `Unsupported filling mode`.

## Установка Stage 2

1. Запустите диагностику, сохраните `Stage1_Report.txt` (пришлите ключевые
   цифры — сверим с пресетами).
2. `MQL5/Experts/*.mq5` → `MQL5/Experts/`, компиляция в MetaEditor.
3. `MQL5/Presets/*.set` → папка пресетов.
4. Счета 1–2 — только Hedging-счета. Если ваш ProCent открыт в Netting —
   откройте отдельный Hedging-счёт у брокера (RoboForex позволяет).
5. Время сессий (EA-03, EA-04) — серверное. Сверьте `TimeCurrent()`.

## Открытые вопросы для утверждения Stage 1

- [ ] Margin Mode из отчёта (Hedging/Netting)?
- [ ] Filling bitmask по каждому символу?
- [ ] XAUUSD: убыток на мин. лоте при SL 200 п. (ожидаем ~200 центов)?
- [ ] Реальные имена символов с суффиксами (если скрипт нашёл `EURUSD.pro` и т.п.)?
