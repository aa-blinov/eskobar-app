# Теорема Эскобара — ML-классификатор

«Шо то хуйня, шо это хуйня». Классификатор безальтернативного выбора: когда все
варианты плохи, правильный ответ — добавить третий, **Эскобар**.

Две модели на выбор:
- **BGE (по умолчанию в веб-UI):** эмбеддинги `deepvk/USER-bge-m3` (XLM-RoBERTa,
  sentence-transformers) + logreg-голова на numpy. Честный test **79.0%** (162 фразы).
- **Naive Bayes:** word/char n-grams на pure Python, без зависимостей. Test 61.7%.
  Используется как fallback, если torch/sentence-transformers не установлены.

## Быстрый старт

```bash
python server.py          # веб-UI на http://127.0.0.1:8777
```

Шрифты для UI лежат в `assets/fonts/` (Unbounded + Golos Text, OFL, kirillic + latin).

## BGE-модель (deepvk/USER-bge-m3)

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install sentence-transformers
python train_bge_head.py    # обучить голову на living-данных (первый раз скачает энкодер ~1.4 ГБ)
python eval_bge.py          # сравнение NB vs BGE на одном holdout
```

- `bge_model.py` — frozen эмбеддинги + logreg/kNN голова, кэш эмбеддингов
- `bge_head.npz` — обученная logreg-голова (12 КБ, в репозитории)
- `train_bge_head.py` — переобучение головы после новой разметки
- Сервер выбирает BGE автоматически, если установлены зависимости и есть голова;
  иначе fallback на Naive Bayes. CLI: `python eskobar.py --bge A B`
- Честное сравнение на одном живом holdout (162 фразы): **BGE-logreg 79.0%**,
  BGE-kNN 69.1%, NB 61.7%. Слепое пятно BGE — сарказм без контекста.

## CLI

```bash
python eskobar.py "вариант A" "вариант B"       # классифицировать
python eskobar.py                                # интерактивный режим
python eskobar.py --train                        # переобучить NB-модель с нуля
python eskobar.py --teach "текст" хуйня          # онлайн-дообучение NB
python eskobar.py --bge A B                      # BGE-модель (deepvk/USER-bge-m3)
python eskobar.py --legacy A B                   # старая эвристика без ML
```

Код выхода: `0` — выбор сделан, `1` — сработала теорема Эскобара, `2` — ошибка.

## Веб-API

| Endpoint | Тело | Ответ |
|----------|------|-------|
| `POST /api/classify` | `{"options": ["...", "..."]}` | метки + вероятности по классам + вердикт |
| `POST /api/feedback` | `{"option": "...", "label": "норм\|так себе\|хуйня"}` | дообучение + сохранение модели |

Сервер следит за `mtime` модели и подхватывает дообучение из CLI без перезапуска.

## Данные и метрики

- `manual_seed.json` — 87 ручных примеров (ядро)
- `living_data.json` — 556 живых примеров по ситуациям разработки: кодинг,
  ревью, тесты/CI, деплой, инциденты, планирование, стек, документация,
  карьера, коммуникации, легаси, пет-проекты, обучение. С контрастными парами
  (одинаковая ситуация → разный исход → разная метка), сарказмом и
  пограничными кейсами. Итого 643 размеченных вручную примера,
  баланс 222/206/215.
- `generate_data.py` — генератор синтетики (шаблоны × слоты, сид 42).
  **Вывод эксперимента: синтетика вредит обобщению на живой язык** —
  валидация выбрала `synth_ratio=0`. Production-модель обучена только на живых
  данных: `python generate_data.py 0 && python eskobar.py --train`
- `eval.py` — честная оценка: стратифицированный split живых данных на
  train/validation/test, подбор гиперпараметров на validation, тест открывается
  один раз. Синтетика в тест не попадает.
- `train_data.json` — датасет для `--train` (сейчас: 643 живых примера)
- `model.json` — production NB-модель (9528 признаков)
- `bge_head.npz` — production BGE-голова

**Честная метрика на живом holdout (162 фразы): BGE-logreg 79.0%**, BGE-kNN 69.1%,
NB 61.7%. На первом маленьком тесте (90 фраз) BGE показывал 85.6% — с ростом
датасета тест стал разнообразнее и сложнее, оценка приземлилась. Это честная
цена репрезентативности. Граница «норм»/"так себе" размыта даже для человека;
сарказм без контекста — слепое пятно обеих моделей.

## Структура

```
eskobar.py        CLI + вердикты (NB по умолчанию, --bge для BGE)
generate_data.py  генератор синтетических кейсов (опция, не для production)
eval.py           честная оценка NB: train/val/test на живых данных
eval_bge.py       сравнение NB vs BGE-logreg vs BGE-kNN на одном сплите
model.py          Naive Bayes: fit / partial_fit / predict_proba / save / load
bge_model.py      BGE эмбеддинги + logreg/kNN голова + кэш эмбеддингов
train_bge_head.py переобучение BGE-головы на живых данных
server.py         HTTP-сервер (stdlib) + JSON API + раздача статики
index.html        UI в стиле необрутализма
manual_seed.json  ядро ручной разметки (87)
living_data.json  живые примеры (275): домены, стили, сарказм
bge_head.npz      обученная BGE logreg-голова
assets/fonts/     self-hosted шрифты + fonts.css
```

## Лицензия

Код — WTFPL. Шрифты — SIL Open Font License (Unbounded, Golos Text).
Мем про Эскобара принадлежит интернету.
