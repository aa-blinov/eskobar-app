# Теорема Эскобара — ML-классификатор

«Шо то хуйня, шо это хуйня». Классификатор безальтернативного выбора: когда все
варианты плохи, правильный ответ — добавить третий, **Эскобар**.

Две модели на выбор:
- **BGE (по умолчанию в веб-UI):** эмбеддинги `deepvk/USER-bge-m3` (XLM-RoBERTa,
  sentence-transformers) + logreg-голова на numpy. Честный test **85.6%**.
- **Naive Bayes:** word/char n-grams на pure Python, без зависимостей. Test 58.9%.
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
- Честное сравнение на одном живом holdout (90 фраз): **BGE-logreg 85.6%**,
  BGE-kNN 78.9%, NB 58.9%. Слепое пятно BGE — сарказм без контекста.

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
- `living_data.json` — 275 живых примеров: разные домены (код, карьера, учёба,
  быт, выбор), стили, сарказм, пограничные кейсы. Без шаблонов.
- `generate_data.py` — генератор синтетики (шаблоны × слоты, сид 42).
  **Вывод эксперимента: синтетика вредит обобщению на живой язык** —
  валидация выбрала `synth_ratio=0`. Production-модель обучена только на живых
  данных: `python generate_data.py 0 && python eskobar.py --train`
- `eval.py` — честная оценка: стратифицированный split живых данных на
  train/validation/test, подбор гиперпараметров на validation, тест открывается
  один раз. Синтетика в тест не попадает.
- `train_data.json` — датасет для `--train` (сейчас: 362 живых примера)
- `model.json` — production-модель (6260 признаков)

**Честная метрика на живом holdout: ~55–64% accuracy** (3 класса с размытой
границей «норм»/"так себе", сарказм). Наивная метрика на синтетическом holdout
была 96.8% — она мерила угадывание шаблонов генератора, а не понимание языка.
Граница «норм»/"так себе" размыта даже для человека; сарказм мешку слов не
покоряется в принципе.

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
