# Результаты проверок этапа 3 (раунд 4)

Дата прогона: см. историю git; итоговый коммит ветки: 48bba75d7dfbf1df5ade07b8f856f2b20ed640ee
(прогоны ниже сделаны на дереве, идентичном по коду; расхождение только в тексте README)

## Тесты
```
............................                                             [100%]
100 passed in 36.17s
------------------------------------------------------------------------------
Все 96 тестов прошли за 35.20 с
```

## sha256 одиночного файла
```
5e500a82355b8a99bac40490ef67056fa6576e38990b845cf0f2bc2137f00f2d  glazami_single.py
4318 glazami_single.py
```

## Сверка после независимого клона (7cbc4f5)

```
клон: 7cbc4f5e7d59a5117232588c301bde05b5a04143
sha256 до пересборки: 5e500a82355b8a99bac40490ef67056fa6576e38990b845cf0f2bc2137f00f2d
sha256 после пересборки: 5e500a82... (тот же) -> одиночный файл соответствует пакету
pytest: 100 passed
selftest: 96 passed
```

## Воспроизведение
```
.venv/bin/python scripts/build_single.py && .venv/bin/python -m pytest -q
.venv/bin/python glazami_single.py selftest
.venv/bin/python scripts/mc_sensitivity.py --stop-atr 8 --sims 800 --block 1,2,5,10,21,42,63
.venv/bin/python -m glazami.cli validate --jobs 2 --is-days 756 --oos-days 252 --mc-sims 2000
```
