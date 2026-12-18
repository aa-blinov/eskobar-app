#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генератор синтетических кейсов для обучения ML-классификатора Эскобара.

Комбинаторика: шаблоны фраз x слоты (техстек, проблемы, процессы) ->
1000 уникальных примеров с балансом классов. Плюс лёгкий шум (регистр)
для робастности. Результат: train_data.json = manual_seed.json + синтетика.

Запуск: python generate_data.py [N]     (по умолчанию 1000)
"""

import json
import random
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent
SEED_PATH = BASE_DIR / "manual_seed.json"
LIVING_PATH = BASE_DIR / "living_data.json"
OUT_PATH = BASE_DIR / "train_data.json"

RNG = random.Random(42)  # воспроизводимо

# ---------- Слоты ----------

TECH = [
    "реакт", "ангуляр", "вью", "сvelte", "джанго", "рельсы", "ларавель",
    "кубер", "докер", "кафка", "редис", "постгрес", "мамонт", "графана",
    "микросервисы", "монолит", "серверлесс", "графкюэль", "рест", "сокеты",
    "1с", "сап", "фортран", "кобол", "плюсы", "раст", "го", "питон",
]

PROBLEM = [
    "баги сыпятся", "утечки памяти", "падает по пятницам", "костыли везде",
    "хардкод на хардкоде", "дедлайн горит", "тестов нет", "документация врёт",
    "логи нечитаемые", "миграции удаляют данные", "зависает под нагрузкой",
    "заводится раз в месяц", "завимости на пол-интернета", "код никто не читал",
    "релиз без отката", "алерты постоянные", "техдолг как гора",
]

PROCESS = [
    "релиз", "деплой", "код-ревью", "миграция", "созвон", "спринт",
    "онбординг", "планёрка", "ретро", "дейли", "инцидент", "hotfix",
]

GOOD = [
    "чистый код", "полные тесты", "честная документация", "автоматизация",
    "быстрый отклик", "надёжная работа", "понятная архитектура",
    "нулевой техдолг", "гладкие релизы", "приятный код-ревью",
]

PEOPLE = [
    "команда", "тимлид", "коллеги", "заказчик", "пользователи", "сосед по опенспейсу",
]

PLACE = [
    "удалёнка", "офис", "опенспейс", "когворкинг", "договорённость с заказчиком",
]

# ---------- Шаблоны ----------

TEMPLATES = {
    "хуйня": [
        "{tech} — сплошная хуйня, {problem}",
        "опять {tech}: {problem}",
        "{process} на {tech} превратился в кошмар: {problem}",
        "ненавижу {tech}, потому что {problem}",
        "{tech} с {problem} — это пиздец",
        "очередной {process}: {problem}, и всё на {tech}",
        "{problem} — типичный {tech}",
        "бля, {tech} и {problem}",
        "как {problem} смогли выкатить на {tech}",
        "{process} сорван: {problem}",
        "легаси {tech}, {problem}, nobody touches it",
        "выбор между {tech} с {problem} и полным переписыванием",
        "{people} опять {problem} на {tech}",
        "работа мечты оказалась хуйнёй: {tech}, {problem}",
    ],
    "так себе": [
        "{tech} в принципе норм, но {problem}",
        "ну {tech} так себе: работает, хотя {problem}",
        "{process} прошёл средне, {problem} но терпимо",
        "{tech} сойдёт, если закрыть глаза на {problem}",
        "вроде ок, но {problem}",
        "{tech}: не идеально, не ужас, просто {problem}",
        "нормальный {process}, ничего особенного",
        "{tech} работает через раз — так себе вариант",
        "можно было лучше, но и не хуже: {tech} и {problem}",
        "{process} на троечку, {problem}",
        "терпимый {tech}, {problem} бесит но живём",
        "{people} нормальные, но {problem}",
        "средненький {tech} для пет-проекта",
        "пока работает — не трогай: {tech}, {problem}",
    ],
    "норм": [
        "{tech} — чисто, быстро, надёжно",
        "отличный {tech}: {good}",
        "{process} прошёл гладко, {good}",
        "{tech} с {good} — это любовь",
        "кайф: {good} и {tech}",
        "{people} топ, {good}, рекомендую",
        "{tech} просто работает, {good}",
        "идеальный {process}: {good}",
        "люблю {tech} за {good}",
        "{good} — лучший выбор, {tech} отдыхает",
        "чистый {tech}, {good}, ноль костылей",
        "{process} без багов и нервов: {good}",
        "работа мечты: {place}, {good}",
        "{tech} покорил: {good}",
    ],
}


def fill(template: str) -> str:
    """Подставляет слоты; повторяющиеся слоты в одном шаблоне разрешены."""
    slots = {
        "tech": RNG.choice(TECH),
        "problem": RNG.choice(PROBLEM),
        "process": RNG.choice(PROCESS),
        "good": RNG.choice(GOOD),
        "people": RNG.choice(PEOPLE),
        "place": RNG.choice(PLACE),
    }
    result = template
    for key, value in slots.items():
        result = result.replace("{" + key + "}", value)
    return result


def add_noise(text: str) -> str:
    """Лёгкий шум: иногда регистр, иногда лишние пробелы."""
    r = RNG.random()
    if r < 0.06:
        text = text.upper()
    elif r < 0.12:
        text = text.capitalize()
    if RNG.random() < 0.05:
        text = text.replace(" ", "  ", 1)
    return text


def generate(n_per_class: int) -> list[dict]:
    samples = []
    seen = set()
    for label, templates in TEMPLATES.items():
        count = 0
        attempts = 0
        while count < n_per_class and attempts < n_per_class * 100:
            attempts += 1
            text = add_noise(fill(RNG.choice(templates)))
            key = text.lower().strip()
            if key in seen:
                continue
            seen.add(key)
            samples.append({"text": text, "label": label})
            count += 1
        if count < n_per_class:
            print(f"WARNING: для {label} сгенерировано только {count}")
    RNG.shuffle(samples)
    return samples


def main() -> None:
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    n_per_class = total // len(TEMPLATES)

    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    living = json.loads(LIVING_PATH.read_text(encoding="utf-8")) if LIVING_PATH.exists() else []
    manual = seed + living
    synth = generate(n_per_class)

    # Дедуп против ручных данных
    manual_keys = {s["text"].lower().strip() for s in manual}
    synth = [s for s in synth if s["text"].lower().strip() not in manual_keys]

    all_samples = manual + synth
    OUT_PATH.write_text(json.dumps(all_samples, ensure_ascii=False, indent=1), encoding="utf-8")

    dist = {}
    for s in all_samples:
        dist[s["label"]] = dist.get(s["label"], 0) + 1
    print(f"Итого в {OUT_PATH.name}: {len(all_samples)} примеров "
          f"(ручные {len(manual)} = seed {len(seed)} + living {len(living)}, "
          f"синтетика {len(synth)})")
    print(f"Распределение: {dist}")


if __name__ == "__main__":
    main()
