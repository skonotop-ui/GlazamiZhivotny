# Архив исследовательских артефактов (SUPERSEDED)

Здесь лежат модели и результаты, которые **заменены** более поздними версиями.
Файлы сохранены без изменений: это след истории аудита, а не рабочий код.

Рабочая версия — в корне `audit/`:
`pyramid_model_v31.py` (v3.1.3) и `results_v31/`.

## Что здесь и почему

| Файл | Версия | Статус | Чем заменён |
|---|---|---|---|
| `pyramid_model.py` | v1 | SUPERSEDED | `pyramid_model_v31.py` |
| `pyramid_model_v2.py` | v2 | WITHDRAWN | `pyramid_model_v31.py` |
| `pyramid_model_v3.py` | v3 | SUPERSEDED | `pyramid_model_v31.py` |
| `verify_v3.py` | v3 | SUPERSEDED | `verify_v31.py` |
| `results_v3/` | v3 | SUPERSEDED | `results_v31/` |

## Соответствие путей

Пути в исторических разделах отчёта
[`AUDIT_CentAccelerator_Pyramid_v110.md`](../../AUDIT_CentAccelerator_Pyramid_v110.md)
указаны такими, какими были на момент написания. После архивации они
сместились:

| Было | Стало |
|---|---|
| `audit/pyramid_model.py` | `audit/archive/pyramid_model.py` |
| `audit/pyramid_model_v2.py` | `audit/archive/pyramid_model_v2.py` |
| `audit/pyramid_model_v3.py` | `audit/archive/pyramid_model_v3.py` |
| `audit/verify_v3.py` | `audit/archive/verify_v3.py` |
| `audit/results/…` | `audit/archive/results_v3/…` |

Текст отчёта сознательно **не переписан**: правка путей в историческом
документе скрыла бы, где файлы лежали в момент проверки.

## Важно

Модели в архиве считают по правилам, которые впоследствии были признаны
дефектными (хронология внутри бара, округление лотов, размерность).
Их числа **нельзя** цитировать как актуальные. Актуальные — в
[`../V313_SUMMARY.md`](../V313_SUMMARY.md) и в отчёте, раздел 4f.
