# Контракт отчёта Stage 1 — SCHEMA 2 (проектирование v1.26)

**Статус: реализовано в `tools/validate_stage1_v126.py`.** Валидатор v1.25
(`tools/validate_stage1.py`) не изменён и продолжает работать; SCHEMA 2 живёт рядом
отдельным модулем. Тесты контракта — `tests/test_stage1_schema_v2.py`, 28 штук, все
проходят.

Документ отвечает на два замечания аудита: «обозначение версии — не схема» и «вывод
валидатора нельзя использовать как разрешение на запуск».

---

## 1. Что есть сейчас (факты)

| Компонент | Строка | Что там |
|---|---|---|
| `MQL5/Scripts/Stage_1_Broker_Diagnostics.mq5` | 68 | `STAGE 1: ... DIAGNOSTICS REPORT v1.25` — версия только в заголовке текста |
| `tools/validate_stage1.py` | 3, 151 | `v1.25` в докстроке и в заголовке вывода |
| `docs/Stage1_Report_TEMPLATE.txt` | 1 | `(шаблон для вставки в чат, v1.25)` |

Разбор в валидаторе устроен как набор регулярных выражений (`parse_report`, стр. 41–121).
Чего не хватает для контракта:

- идентификатора версии **внутри** отчёта;
- набора обязательных полей как данных, а не как списка в коде проверок;
- правил типов и допустимых значений;
- проверки версии и отказа при несовместимой версии;
- чтения четырёх полей шаблона: `Margin Call Level`, `Trade Allowed`, `EA Allowed`,
  `Swaps` — в валидаторе **0 совпадений**.

Частичное разделение ответственности уже есть: стр. 305–311 делит проблемы на
`structural_fail` и `risk_fail`. Но стр. 318–322 всё равно печатает решение о Stage 2.

---

## 2. Идентификатор версии

```
STAGE1_SCHEMA: 2
```

Правила:

| Правило | ID | Поведение |
|---|---|---|
| Маркер присутствует ровно один раз | S2-V01 | иначе `BLOCKED` |
| Расположен до блока `Broker:` | S2-V02 | иначе `BLOCKED` |
| Значение — целое число | S2-V03 | иначе `BLOCKED` |
| Значение равно `2` | S2-V04 | `1` или меньше — `BLOCKED` «устаревшая версия»; больше — `BLOCKED` «неизвестная версия» |

Скрипт печатает маркер всегда. Молчаливого приёма отчёта без маркера не существует:
отчёт v1.25 после перехода получает `BLOCKED`, а не «пройдено по-старому».

---

## 3. Обязательные поля

`NOT COLLECTED` — это отсутствие данных, а не значение. Любое поле с этим текстом
считается непредоставленным.

### 3.1 Блок счёта

| Поле | Тип | Допустимые значения |
|---|---|---|
| Broker | строка | непустая |
| Server | строка | непустая |
| Account Login | целое | > 0 |
| Trade Mode | перечисление | `DEMO`, `REAL`, `CONTEST` |
| Currency | токен | непустой; **не интерпретируется**, используется только для точного сравнения |
| Margin Mode | перечисление | `HEDGING`, `NETTING` |
| Leverage | целое | ≥ 1 |
| Balance | число | конечное |
| Equity | число | конечное |
| Margin Used | число + валюта | ≥ 0; код валюты обязателен (`S2-C01`), код = `Currency` (`S2-F05`); `NOT COLLECTED` → `BLOCKED` |
| Free Margin | число + валюта | код валюты обязателен; **может быть отрицательной** (`Equity < Margin Used`) — это не дефект; проверка `Free Margin ≈ Equity − Margin Used` в допуске на округление, расхождение → `BLOCKED` |
| Stop Out Mode | перечисление | `PERCENT`, `MONEY` |
| Stop Out Level | число + суффикс | ≥ 0; суффикс `%` при `PERCENT`, валюта счёта при `MONEY` |
| Margin Call Level | число + суффикс | то же правило |
| Trade Allowed | перечисление | `YES`, `NO` |
| EA Allowed | перечисление | `YES`, `NO` |
| Terminal Build | целое | > 0 |

### 3.2 Блок символа (× 8 обязательных инструментов)

| Поле | Тип | Допустимые значения |
|---|---|---|
| Digits / Point | целое / число | ≥ 0 / > 0 |
| Current Spread (pts) | целое | ≥ 0 |
| Volume Min / Step / Max | три числа | > 0, step > 0, max ≥ min |
| Contract Size | число | > 0 |
| Tick Size / Tick Value | два числа | > 0 |
| Stops Level / Freeze Level | два целых | ≥ 0 |
| Swaps (Long / Short) | два числа | конечные, знак любой |
| Filling Modes Bitmask | целое | 1..7 |
| Execution Mode | перечисление | `MARKET`, `INSTANT`, `REQUEST`, `EXCHANGE` |
| Order Modes Bitmask | целое | ≥ 0 |
| Margin for MinLot (N) | число + валюта | > 0, код валюты обязателен; N — объём лота, обязан совпасть с `Volume Min` (`S2-F04`) |
| Loss on MinLot at N pts SL | число + валюта | > 0, код валюты обязателен; N сверяется с `--sl-points` (`S2-R04`) |

### 3.3 Полнота и целостность — `S2-S01`

| Требование | Проверка |
|---|---|
| маркер `END OF REPORT` | отдельная строка, ровно один раз |
| заголовки `[1. ACCOUNT PARAMETERS]`, `[2. SYMBOLS SPECIFICATIONS]`, `[3. DATA COMPLETENESS]` | каждый встречается **ровно один раз** |
| счётчики `Collected`/`Missing`/`File write errors` | каждый присутствует ровно один раз (`S2-S02` при дубле, `S2-S01` при отсутствии); целые числа |
| `Collected fields` | равно числу обязательных полей с реально собранным значением — измеряется по телу отчёта, а не сравнивается с выдуманной константой |
| `Missing fields` | равно числу обязательных полей со значением `NOT COLLECTED` |
| `File write errors` | `0` |

Счётчики проверяются по телу: отчёт, где `Collected fields: 0` при 113 заполненных
полях, блокируется. Отсюда следствие, принятое владельцем: отчёт старого сборщика,
считающего поля по группам, будет `BLOCKED`, пока счётчики не станут построчными.

### 3.4 Правила разбора и структуры

| ID | Условие срабатывания | Результат |
|---|---|---|
| S2-S02 | метка поля встречается в блоке больше одного раза; блок `--- SYMBOL ---` встречается больше одного раза (регистр символа не различается); счётчик `Collected`/`Missing`/`File write errors` встречается больше одного раза | `BLOCKED`: значение не выбирается ни первое, ни последнее, даже если дубли совпадают |
| S2-C01 | денежное поле без кода валюты (`4000.00`, `5`) | `BLOCKED`: единицы неизвестны |
| S2-F03 | ошибка разбора числа в любом поле: `1e3`, `.5`, `5.`, `+5`, `1,000.00`; `Stop Out Level` не вида `N%` при `PERCENT` (в том числе `20`, `20 %`, `20,00%`) | `BLOCKED`: один идентификатор на все ошибки разбора, независимо от суффикса |
| S2-F04 | несовпадение N в `Margin for MinLot (N)` с `Volume Min`; маржа или убыток ≤ 0; некорректные объёмы, размер контракта, тик, спред, битмаски | `BLOCKED`: расчёт маржи на неверном объёме не выполняется |
| S2-F05 | код валюты денежного поля не совпадает с `Currency` счёта | `BLOCKED`: только расхождение валют, без ошибок разбора |
| S2-F06 | `Margin Call Level` не вида `N%` или `N XXX`, либо суффикс не согласован с режимом; `Swaps (Long / Short)` — не два числа | `BLOCKED` |
| S2-R03 | убыток мин. лота при SL `N` больше лимита `--risk` (строгое `>`) | `BLOCKED` с ценой пункта и допустимым SL |
| S2-R04 | `--sl-points` не совпадает с `N` в строке убытка, либо `at N pts SL` отсутствует | `BLOCKED` |

`S2-R03` и `S2-R04` относятся к группе `RISK`, остальные — к `VALIDATION`.

### 3.5 Политика `Trade Allowed: NO` и `EA Allowed: NO`

Значение `NO` — не форматная мелочь, а факт о счёте: брокер запретил торговлю
или советники. Такой отчёт блокируется явно:

| ID | Условие | Результат |
|---|---|---|
| S2-P01 | `Trade Allowed: NO` | `BLOCKED` — торговля на счёте запрещена |
| S2-P02 | `EA Allowed: NO` | `BLOCKED` — советники на счёте запрещены |

Правило принято владельцем как консервативное: молча пропускать запрет брокера
нельзя, иначе следующий этап запускался бы на счёте, где торговля невозможна.
Обратное неверно: `YES` ничего не разрешает и не является допуском (§4).

---

## 4. Три результата вместо одного

Сейчас валидатор смешивает проверку и допуск. Предлагается три раздельных исхода.

| Результат | Кто выносит | Что означает |
|---|---|---|
| **validation** | `validate_stage1.py` | отчёт соответствует SCHEMA 2 по составу, типам и целостности |
| **risk** | `validate_stage1.py`, отдельная секция | параметры риска укладываются в заданные лимиты |
| **admission** | отдельный шаг, которого сейчас нет | допуск к Stage 2; по умолчанию `NOT GRANTED` |

Требования к выводу валидатора:

```
VALIDATION: PASS | BLOCKED (n)
RISK:       PASS | BLOCKED (n)
ADMISSION:  NOT EVALUATED HERE
```

Слова «Stage 2 разрешён» из вывода валидатора удаляются. `ADMISSION` выносится
отдельным инструментом и только по явному решению владельца — успешная проверка отчёта
допуском не является.

Каждое сообщение о блокировке несёт идентификатор правила (`S2-V01`, `S2-M04`, …).
Без него тест проходил бы на любом отказе по другой причине, то есть давал бы ложный
зелёный. Это требование появилось из тестов, а не из удобства.

Коды возврата: `0` — validation и risk пройдены; `2` — есть блокировки; `1` — ошибка
использования или ввода-вывода.

---

## 5. Замена универсального порога плеча

`MIN_LEVERAGE = 1000` (стр. 27, применяется на 207–208) убирается. Вместо него —
проверки по фактическим параметрам счёта и инструментов:

| Проверка | ID | Смысл |
|---|---|---|
| Маржа мин. лота ≤ Equity | S2-L01 | иначе на счёте нельзя открыть даже минимальный объём |
| Согласованность `Free Margin` и `Equity − Margin Used` | S2-M02 | расхождение означает, что поля собраны из разных моментов; идентификатор один — `S2-L04` из первой редакции отменён |
| Условие A из [STAGE1_MARGIN_MATH.md](STAGE1_MARGIN_MATH.md) | S2-L02 | `M_used + M_new < 100·E/(k·S)` — неравенство строгое; **формула первой редакции была неверна и заменена** |
| Плечо записывается, но не сравнивается с числом | S2-L03 | плечо — факт для расчёта маржи, а не критерий |

Плечо 1:500 не блокируется само по себе: блокировка возможна только по нехватке маржи
или запаса до Stop Out. Числовые константы в проверках допускаются только как
отношения, привязанные к полям отчёта.

**S2-L02 реализован на принятых параметрах** (см. §9): `k = 1.5`, `M_new` — сумма
маржи минимальных лотов обязательных символов, `MONEY` — ручная проверка. Это
значения, принятые владельцем как консервативные, а не выведенные математически:
математика даёт только неравенство, а `k`, способ оценки `M_new` и трактовку
`MONEY` задают политикой.

Отдельно о состоянии реализации: поле `Margin Used` **предусмотрено контрактом** (§3.1),
но сборщик пока не реализован — скрипт `Stage_1_Broker_Diagnostics.mq5` на ревизии
`71f4846` выводит `Balance` и `Equity`, а `ACCOUNT_MARGIN` и `ACCOUNT_FREEMARGIN` не
запрашивает. Пока поле не собирается, проверка обязана давать `BLOCKED`, а не `PASS`.
Это про состояние кода, а не про отсутствие поля в схеме.

---

## 6. Валюта и единицы

1. Каждое денежное поле несёт код валюты; сравнение только точное, без нормализации.
2. «Центовый счёт» отдельно не моделируется: если брокер отдаёт валюту счёта, отчёт
   содержит её как есть, и никакой множитель 100 не применяется.
3. Неопределённый параметр `--units-per-lot` отменён. Вместо него определены
   `contract_size`, `point`, `tick_size` и `tick_value` с точными источниками
   (см. [STAGE1_MARGIN_MATH.md](STAGE1_MARGIN_MATH.md), §8); денежная стоимость пункта —
   `point_value = tick_value × (point / tick_size)`.
4. Размер лота считается из лимита риска: `v = risk_money / (n × point_value)` с
   округлением вниз до `vol_step`. Прежнее правило «0.10 лота на 1000 единиц»
   остаётся только способом задать `risk_money` вручную.
5. `tick_value` уже в валюте счёта, поэтому курсовой пересчёт в расчёте не участвует,
   а `contract_size` не входит в денежные формулы напрямую.

---

## 7. План тестов (пишутся до реализации)

| ID | Тест | Ожидание |
|---|---|---|
| S2-V01 | маркер отсутствует | BLOCKED |
| S2-V01 | маркер дважды | BLOCKED |
| S2-V02 | маркер после `Broker:` | BLOCKED |
| S2-V03 | `STAGE1_SCHEMA: two` | BLOCKED |
| S2-V04 | `STAGE1_SCHEMA: 1` | BLOCKED, «устаревшая версия» |
| S2-V04 | `STAGE1_SCHEMA: 3` | BLOCKED, «неизвестная версия» |
| S2-V04 | `STAGE1_SCHEMA: 2` | проходит дальше |
| S2-F01 | отсутствует `Margin Call Level` | BLOCKED |
| S2-F01 | отсутствует `Trade Allowed` / `EA Allowed` / `Swaps` | BLOCKED |
| S2-F02 | `Trade Mode: DEMON` | BLOCKED |
| S2-F03 | `Leverage: 0` | BLOCKED |
| S2-F04 | `Filling Modes Bitmask: 8` | BLOCKED |
| S2-F05 | валюта маржи ≠ валюте счёта | BLOCKED |
| S2-L01 | маржа мин. лота > Equity | BLOCKED |
| S2-L02 | запас до Stop Out меньше маржи ног (условие A) | BLOCKED |
| S2-M01 | `Margin Used` отсутствует | BLOCKED, «занятая маржа не собрана» |
| S2-M02 | `Free Margin` не согласуется с `Equity − Margin Used` | BLOCKED |
| S2-M03 | `Stop Out Mode: MONEY` | автоматический допуск BLOCKED |
| S2-M04 | `S = 0` или `S ≥ 100` | BLOCKED |
| S2-M05 | `k·S ≥ 100` | BLOCKED с указанием причины |
| S2-M06 | равенство в условии A на точно представимых числах (`E=1000`, `S=25`, `k=1`, маржа `4000`) | BLOCKED |
| S2-M07 | маржа `3333.33` при `S=20`, `k=1.5` | **PASS** — это ниже потолка `10000/3`, а не граница |
| S2-L03 | плечо 1:500 при достаточной марже | PASS |
| S2-R01 | валидатор не печатает «Stage 2 разрешён» | нет такой строки ни при каком вводе |
| S2-R02 | валидатор печатает `ADMISSION: NOT EVALUATED HERE` | всегда |
| S2-F03 | `Account Login: 1234.5` | BLOCKED |
| S2-F05 | `Stop Out Level: 20` при `PERCENT` | BLOCKED, суффикс `%` обязателен |
| S2-F06 | `Margin Call Level: 50.00 USD` при `PERCENT`; `Swaps: abc / def` | BLOCKED |
| S2-P01 | `Trade Allowed: NO` | BLOCKED |
| S2-P02 | `EA Allowed: NO` | BLOCKED |
| S2-R03 | `--risk 1.99` при убытке 2.00; `--risk 2` при том же убытке | BLOCKED / PASS (условие строгое) |
| S2-R04 | `--sl-points 150` при строке `at 200 pts SL` | BLOCKED |
| S2-S02 | две строки `Equity`; второй блок `--- EURUSD ---` | BLOCKED, значение не выбирается |
| S2-C01 | денежные поля без кода валюты (`4000.00`) | BLOCKED |
| S2-F03 | `Equity: 1e3`, `.5`, `Stop Out Level: 20` | BLOCKED, один id на все ошибки разбора |
| S2-F04 | `Margin for MinLot (0.02)` при `Volume Min 0.01` | BLOCKED |
| S2-S01 | нет `[1. ACCOUNT PARAMETERS]`; `Collected fields: 0` при 113 полях | BLOCKED |
| S2-V02 | `Broker:` в первой строке, маркер ниже | BLOCKED |

Тесты писались первыми и до реализации падали; сейчас реализация есть и все
проходят.

### 7.1 Исполняемые тесты

`tests/test_stage1_schema_v2.py` — 78 тестов:

| Группа | Штук |
|---|---|
| `ContractTest` — поведение валидатора v1.26 | 72 |
| `MoneyParserTest` — тройной результат `money()` | 2 |
| `SpecNumbersTest` — арифметика `STAGE1_MARGIN_MATH.md` | 4 |
| **Всего** | **78** |

Плюс `tests/test_rule_registry.py` — 6 тестов структурной трассировки.

| Режим | Что показывает |
|---|---|
| `python3 -m unittest tests.test_stage1_schema_v2` | 78 тестов, OK |
| `python3 tools/check_schema2_red.py` | контроль пяти условий: 78 тестов, 0 падений, 0 ошибок, 0 неожиданных успехов, код 0; выполняется в CI job `SCHEMA 2 contract` |

Контроллер принимает прогон только при одновременном выполнении пяти условий:
тестов ровно 78, падений 0, ошибок выполнения 0, неожиданных успехов 0, код
возврата unittest нулевой. Проверять одно число `FAIL:` недостаточно: при
падении одного теста и одновременной ошибке выполнения счётчики разошлись бы, и
ложное подтверждение прошло бы. Сам контроллер покрыт тестами
`tests/test_check_schema2_red.py` — 8 случаев.

Пометки `expectedFailure` сняты при появлении реализации: теперь тест, разошедшийся
с контрактом, падает обычным образом и роняет прогон.

Спецификационные тесты (`SpecNumbersTest`) проверяют арифметику
[STAGE1_MARGIN_MATH.md](STAGE1_MARGIN_MATH.md): потолок `4000` точен, маржа на потолке не проходит
строгое `<`, `3333.33` при `S = 20 %`, `k = 1.5` проходит. Они проходят уже сейчас,
потому что проверяют документ, а не валидатор.

---

## 8. Порядок работ и фактический статус

Этапы выполнялись отдельными коммитами, чтобы каждое замечание можно было
проверить изолированно. Фактическое состояние на текущей ревизии — зелёное:
контрактные тесты проходят, контроллер принимает прогон, CI job
`SCHEMA 2 contract` завершается успешно.

| Шаг | Что сделано | Состояние |
|---|---|---|
| 1. Документ контракта | проект без кода | готов |
| 2. Тесты контракта | написаны до реализации; красный прогон был этапом, а не целью | зелёные, 46 тестов |
| 3. Маркер версии и обязательные поля | `S2-V01…V04`, `S2-F01…F06` | реализовано |
| 4. Разделение validation / risk / admission | `VALIDATION` / `RISK` / `ADMISSION: NOT EVALUATED HERE` | реализовано |
| 5. Замена универсального `MIN_LEVERAGE` | проверка маржи по `k·S` | реализовано |
| 6. Валюта и единицы в `tools/` | `S2-C01` (нет кода), `S2-F05` (несовпадение), сообщения с валютой счёта | реализовано |

v1.25 (`tools/validate_stage1.py`) не переписывается задним числом и остаётся
доступной как прежняя версия; SCHEMA 2 вводится как новая версия с явным отказом
от старой.

---

## 9. Принятые по умолчанию параметры

Реализация v1.26 требует значений, которых не даёт математика. Они выбраны
консервативно, только ужесточают проверку и могут быть изменены владельцем:

| Параметр | Значение | Почему |
|---|---|---|
| `--reserve-k` | `1.5` | запас до Stop Out; условие A проверяется на `k·S` |
| `Stop Out Mode: MONEY` | автоматический допуск заблокирован | процентная формула неприменима |
| `Stop Out` вне `(0, 100)` | `BLOCKED` | порог не защищает счёт |
| `k·S ≥ 100` | `BLOCKED` | запас недостижим |
| `Margin Used` / `Free Margin` | `NOT COLLECTED` → `BLOCKED` | без них маржа не считается |
| `Trade Allowed: NO` | `BLOCKED` (`S2-P01`) | запрет брокера — факт о счёте |
| `EA Allowed: NO` | `BLOCKED` (`S2-P02`) | советники на счёте запрещены |
| отсутствие `at N pts SL` в строке убытка | `BLOCKED` (`S2-R04`) | сверять убыток не с чем |

## 10. Границы

Проект не является доказательством пригодности советника. Даже полное прохождение
SCHEMA 2 означает лишь, что отчёт о счёте соответствует формату и не содержит
противоречий. Статистическая состоятельность модели — `NOT VERIFIED`, денежная
калибровка — `BLOCKED`, EA — `FAIL / NOT TRADEABLE`, торговля — `NOT AUTHORIZED`.

---

## 11. Внешние требования (вне области валидатора)

Валидатор проверяет достоверность, полноту и согласованность отчёта. Расчёт размера
лота относится к отдельному компоненту сайзинга и валидатором не исполняется.

| ID | Требование | Статус |
|---|---|---|
| S2-C02 | расчёт лота без `tick_value` недопустим: размер лота считается по `point_value = tick_value × (point / tick_size)` (STAGE1_MARGIN_MATH.md, §8) | внешнее, валидатором не обещается |
| — | счётчики `Collected`/`Missing` в MQL5-скрипте ведутся по строкам | внешнее, требуется правка скрипта (этап сборщика) |

---

## 12. Реестр правил

Единый список: идентификатор, условие, результат, место реализации и тест.
Реестр — источник истины для трассировки; `tests/test_rule_registry.py` проверяет,
что каждое правило из кода есть в реестре, у каждого правила назван существующий тест,
и что в реестре нет правил, которых нет в коде (кроме помеченных «инвариант» или «внешнее»).

Условия сверены с кодом на коммите `0841708`. При следующей правке валидатора эту отметку нужно обновить: она говорит, от какой ревизии отсчитывается сверка.

Страж проверяет **структуру**, а не смысл тестов: тест может существовать и проверять не то.
Содержательный аудит каждого правила выполняется человеком отдельно.

| ID | Условие | Ожидаемый результат | Место реализации | Тест |
|---|---|---|---|---|
| S2-V01 | маркер `STAGE1_SCHEMA` отсутствует или повторяется | BLOCKED | validate_version | test_s2_v01_marker_missing, test_s2_v01_marker_duplicated |
| S2-V02 | маркер расположен после `Broker:` (в том числе если `Broker:` в первой строке) | BLOCKED | check_version | test_s2_v02_marker_after_account, test_s2_v02_broker_in_first_line |
| S2-V03 | `STAGE1_SCHEMA` не целое число | BLOCKED | check_version | test_s2_v03_marker_not_integer |
| S2-V04 | версия схемы меньше или больше поддерживаемой | BLOCKED | check_version | test_s2_v04_old_version, test_s2_v04_unknown_version, test_s2_v04_current_version_passes |
| S2-F01 | обязательное поле отсутствует или не собрано; денежное поле не разобрано; нет `(N)` в строке `Margin for MinLot` | BLOCKED | check_account, check_symbols | test_s2_f01_margin_call_level_required, test_s2_f01_trade_and_ea_allowed_required, test_s2_f01_swaps_required, test_missing_value_reported_once, test_s2_f01_volume_absent_does_not_crash |
| S2-F02 | значение перечисления вне допустимого набора (регистр не различается) | BLOCKED | check_account, check_symbols | test_s2_f02_trade_mode_enum |
| S2-F03 | ошибка разбора числа: `1e3`, `.5`, `5.`, `+5`, `1,000.00`; `Stop Out Level` не вида `N%` при `PERCENT` | BLOCKED | num, check_account | test_s2_f03_leverage_zero, test_s2_f03_account_login_must_be_integer, test_s2_f03_stop_out_malformed_single_id, test_number_grammar_rejects_exponent, test_number_grammar_rejects_leading_dot |
| S2-F04 | N в `Margin for MinLot (N)` не равен `Volume Min`; маржа или убыток ≤ 0; нечисловые или с мусором `Volume Min/Step/Max`, `Contract Size`, `Tick Size/Tick Value`, `Digits/Point`, битмаски, спред | BLOCKED | check_symbols | test_s2_f04_filling_bitmask_out_of_range, test_s2_f04_lot_suffix_must_match_volume_min, test_s2_f04_volume_garbage_blocks_instead_of_crashing, test_s2_f04_bitmask_suffix_rejected, test_s2_f04_contract_size_suffix_rejected |
| S2-F05 | код валюты денежного поля не совпадает с `Currency` счёта | BLOCKED | check_account, check_symbols | test_s2_f05_margin_currency_mismatch |
| S2-F06 | `Margin Call Level` не вида `N%`/`N XXX` (перед кодом валюты пробел обязателен) или суффикс не согласован с режимом; `Swaps` — не два числа | BLOCKED | check_account, check_symbols | test_s2_f06_margin_call_level_not_numeric, test_s2_f06_margin_call_level_wrong_suffix, test_s2_f06_swaps_not_numeric, test_s2_f06_margin_call_currency_needs_space |
| S2-M01 | `Margin Used` отсутствует, не собрано, не разобрано или отрицательно | BLOCKED | check_account | test_s2_m01_margin_used_not_collected, test_s2_m01_negative_margin_used_blocks |
| S2-M02 | `Free Margin` отсутствует или не разобрано; `Free Margin` не согласуется с `Equity − Margin Used` | BLOCKED | check_account | test_s2_m02_free_margin_inconsistent, test_free_margin_may_be_negative |
| S2-M03 | `Stop Out Mode: MONEY` — автоматический допуск невозможен | BLOCKED | check_account | test_s2_m03_money_stop_out_blocks_automated_admission |
| S2-M04 | `Stop Out` вне `(0, 100)` при `PERCENT` | BLOCKED | check_account | test_s2_m04_stop_out_zero, test_s2_m04_stop_out_hundred |
| S2-M05 | `k · StopOut ≥ 100` — запас недостижим по политике | BLOCKED | check_margin | test_s2_m05_reserve_threshold_above_hundred |
| S2-L01 | маржа минимального лота больше `Equity` | BLOCKED | check_symbols | test_s2_l01_margin_above_equity |
| S2-L02 | `M_used + M_new ≥ 100·E/(k·S)` — запаса до Stop Out нет | BLOCKED | check_margin | test_s2_m06_margin_at_exact_ceiling_blocked, test_s2_m06_margin_below_ceiling_passes, test_reserve_k_changes_outcome |
| S2-C01 | денежное поле без кода валюты | BLOCKED | money | test_s2_c01_account_money_without_currency, test_s2_c01_symbol_money_without_currency |
| S2-R03 | убыток мин. лота больше лимита `--risk` (строгое `>`) | BLOCKED | check_symbols | test_risk_limit_equality_passes, test_risk_limit_below_loss_blocks, test_risk_limit_changes_outcome |
| S2-R04 | `--sl-points` не совпадает с `N` в строке убытка | BLOCKED | check_symbols | test_s2_r04_sl_points_argument_is_used, test_s2_r04_matching_sl_points_passes, test_sl_points_must_be_positive |
| S2-P01 | `Trade Allowed: NO` | BLOCKED | check_account | test_s2_p01_trade_allowed_no_blocks |
| S2-P02 | `EA Allowed: NO` | BLOCKED | check_account | test_s2_p02_ea_allowed_no_blocks |
| S2-S01 | маркер `END OF REPORT` отсутствует, не отдельной строкой или встречается больше одного раза; заголовок `[1]`/`[2]`/`[3]` не один; счётчик отсутствует, не целое или не совпадает с телом отчёта | BLOCKED | check_integrity | test_s2_s01_missing_account_heading, test_s2_s01_missing_symbols_heading, test_s2_s01_duplicate_heading, test_s2_s01_collected_counter_must_match_body, test_s2_s01_missing_counter_must_match_body, test_s2_s01_counters_must_be_integer, test_s2_s01_end_marker_exactly_once, test_s2_s01_counter_absent_blocks |
| S2-S02 | поле счёта, поле символа, блок `--- SYMBOL ---` или счётчик `Collected`/`Missing`/`File write errors` встречается больше одного раза | BLOCKED | check_account, check_symbols, Report.load | test_s2_s02_duplicate_account_field, test_s2_s02_duplicate_identical_values_blocked, test_s2_s02_duplicate_symbol_block, test_s2_s02_duplicate_symbol_field, test_s2_s02_duplicate_collected_counter, test_s2_s02_duplicate_missing_counter, test_s2_s02_duplicate_file_write_errors_counter |

### Инварианты вывода

| ID | Условие | Ожидаемый результат | Место реализации | Тест |
|---|---|---|---|---|
| S2-R01 | валидатор никогда не печатает допуск к Stage 2 | инвариант вывода | — | test_s2_r01_no_stage2_permission_string |
| S2-R02 | валидатор всегда печатает `ADMISSION: NOT EVALUATED HERE` | инвариант вывода | — | test_s2_r02_admission_not_evaluated |
