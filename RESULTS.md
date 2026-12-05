# Результаты проверок этапа 3 (раунд 4)

Дата прогона: 2026-12-05 06:04 UTC
Коммит: 4dcb7946a5648619cb3523066495e1380bbacd6b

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

## Воспроизведение
```
.venv/bin/python scripts/build_single.py && .venv/bin/python -m pytest -q
.venv/bin/python glazami_single.py selftest
.venv/bin/python scripts/mc_sensitivity.py --stop-atr 8 --sims 800 --block 1,2,5,10,21,42,63
.venv/bin/python -m glazami.cli validate --jobs 2 --is-days 756 --oos-days 252 --mc-sims 2000
```
