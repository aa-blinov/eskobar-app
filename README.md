# Теорема Эскобара — ML-классификатор

«Шо то хуйня, шо это хуйня». Классификатор безальтернативного выбора: когда все
варианты плохи, правильный ответ — добавить третий, **Эскобар**.

Внутри — настоящий **Multinomial Naive Bayes** на pure Python (без зависимостей):
word unigrams/bigrams + char trigrams, сглаживание Лапласа, онлайн-дообучение.

## Быстрый старт

```bash
python server.py          # веб-UI на http://127.0.0.1:8777
```

Шрифты для UI лежат в `assets/fonts/` (Unbounded + Golos Text, OFL, kirillic + latin).

## CLI

```bash
python eskobar.py "вариант A" "вариант B"       # классифицировать
python eskobar.py                                # интерактивный режим
python eskobar.py --train                        # переобучить модель с нуля
python eskobar.py --teach "текст" хуйня          # онлайн-дообучение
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

- `manual_seed.json` — 87 ручных примеров
- `generate_data.py` — генератор синтетики (шаблоны × слоты, сид 42):
  `python generate_data.py 1000`
- `train_data.json` — итоговый датасет (1086 примеров, баланс 362/362/362)
- `model.json` — обученная модель (4958 признаков)
- Accuracy на holdout 80/20: **96.8%**

## Структура

```
eskobar.py        CLI + вердикты
generate_data.py  генератор синтетических кейсов
model.py          Naive Bayes: fit / partial_fit / predict_proba / save / load
server.py         HTTP-сервер (stdlib) + JSON API + раздача статики
index.html        UI в стиле необрутализма
assets/fonts/     self-hosted шрифты + fonts.css
```

## Лицензия

Код — WTFPL. Шрифты — SIL Open Font License (Unbounded, Golos Text).
Мем про Эскобара принадлежит интернету.
