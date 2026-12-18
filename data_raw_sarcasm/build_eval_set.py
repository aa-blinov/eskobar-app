#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сборщик sarcasm_eval.json (запускался один раз, лежит для воспроизводимости).

Берёт сырой Sarcasm_Headlines_Dataset.json (v1, Rishabh Misra) из этой папки,
детерминированно (seed 42) выбирает 100 саркастических + 100 обычных заголовков
и добавляет ручной русский набор (сарказм + искренний контроль).
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE / "Sarcasm_Headlines_Dataset.json"
OUT = HERE.parent / "sarcasm_eval.json"

N_PER_CLASS = 100
SEED = 42
MAX_LEN = 180  # символов, чтобы эмбеддинги считались быстро


def load_headlines():
    sarc, norm = [], []
    seen = set()
    with open(RAW, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            h = r["headline"].strip()
            if not h or len(h) > MAX_LEN or h in seen:
                continue
            seen.add(h)
            (sarc if r["is_sarcastic"] == 1 else norm).append(h)
    return sarc, norm


RU_SARCASM = [
    ("Конечно, давай выкатим в прод в пятницу вечером, что может пойти не так", "хуйня",
     "саркастичная похвала очевидно плохой практики"),
    ("О, отлично, прод упал — зато весь вечер свободен, можно дебажить", "хуйня",
     "падение прода подано как подарок"),
    ("Прекрасно, что зарплату снова задержали, вот тебе внеплановый отпуск без денег", "хуйня",
     "задержка зарплаты подана как бонус"),
    ("Как здорово, что этот созвон на три часа можно было заменить одним письмом", "хуйня",
     "бессмысленный созвон подан как здравый смысл"),
    ("Замечательно, легаси монолит упал ровно перед демо клиенту", "хуйня",
     "падение перед демо подано как удача"),
    ("Супер, тесты красные, но мы же всё равно мержим в мастер", "хуйня",
     "игнорирование красных тестов подано как крутость"),
    ("Великолепно, клиент просит «простую правку» в воскресенье вечером", "хуйня",
     "работа в выходные подана как комплимент"),
    ("Шикарно, что интернет пропал ровно за час до дедлайна", "хуйня",
     "пропавший интернет подан как везение"),
    ("Прелестно, баг в продакшене нашёлся только после жалоб пользователей", "хуйня",
     "поздно найденный баг подан как милота"),
    ("Ну да, конечно, опенспейс с шумом и созвонами — это же так вдохновляет", "так себе",
     "опенспейс: неприятно, но терпимо"),
    ("Отлично, что код-ревью длится месяц, зато есть время всё обдумать", "так себе",
     "долгое ревью: раздражает, но не катастрофа"),
    ("Как приятно, что документация врёт — хотя бы есть повод читать исходники", "так себе",
     "врящая документация: плохо, но терпимо"),
    ("Прекрасно, что дедлайн перенесли на вчера", "хуйня",
     "невозможный дедлайн подан как забота"),
    ("О, как кстати, что миграция базы удаляет данные — хотя бы скучно не будет", "хуйня",
     "удаление данных подано как развлечение"),
    ("Супер, что созвон в 8 утра — зато весь день впереди", "так себе",
     "ранний созвон: неприятно, но терпимо"),
    ("Как чудесно, что фреймворк тянет за собой пол-интернета зависимостей", "так себе",
     "тяжёлые зависимости: раздражает, но терпимо"),
    ("Отлично, что правки в прод вносят руками по ssh — чувствуешь себя настоящим инженером", "хуйня",
     "правки руками в проде поданы как профессионализм"),
    ("Замечательно, что команда из пяти человек делает работу одного за ту же зарплату", "хуйня",
     "переработка подана как командная работа"),
]

RU_CONTROL = [
    ("Наконец-то пятница, никаких созвонов, можно спокойно отдохнуть", "норм",
     "искренняя радость, НЕ сарказм — контроль"),
    ("Код чистый, тесты зелёные, релиз прошёл без проблем", "норм",
     "искренняя похвала, НЕ сарказм — контроль"),
    ("Работает быстро и надёжно, документация на месте", "норм",
     "искренняя похвала, НЕ сарказм — контроль"),
    ("Зарплату платят вовремя, команда адекватная, задачи интересные", "норм",
     "искренняя похвала, НЕ сарказм — контроль"),
]


def main():
    sarc, norm = load_headlines()
    rng = random.Random(SEED)
    pick_sarc = sorted(rng.sample(sarc, N_PER_CLASS))
    pick_norm = sorted(rng.sample(norm, N_PER_CLASS))

    items = []
    for i, h in enumerate(pick_sarc, 1):
        items.append({"id": f"en_sarc_{i:03d}", "group": "en_headlines_sarcastic",
                      "lang": "en", "text": h, "is_sarcastic": 1})
    for i, h in enumerate(pick_norm, 1):
        items.append({"id": f"en_norm_{i:03d}", "group": "en_headlines_normal",
                      "lang": "en", "text": h, "is_sarcastic": 0})
    for i, (text, expected, note) in enumerate(RU_SARCASM, 1):
        items.append({"id": f"ru_sarc_{i:02d}", "group": "ru_manual_sarcasm",
                      "lang": "ru", "text": text, "expected": expected, "note": note})
    for i, (text, expected, note) in enumerate(RU_CONTROL, 1):
        items.append({"id": f"ru_ctrl_{i:02d}", "group": "ru_manual_control",
                      "lang": "ru", "text": text, "expected": expected, "note": note})

    doc = {
        "_format": (
            "Eval-набор для проверки реакции классификатора теоремы Эскобара на сарказм. "
            "Поле items: список записей. Общие поля: id (уникальный), group (группа), "
            "lang (en/ru), text (текст для классификации). "
            "Группы en_headlines_sarcastic / en_headlines_normal: подвыборка новостных "
            "заголовков из Sarcasm Headlines Dataset v1, поле is_sarcastic (1/0) — "
            "саркастический заголовок или нет; поля expected НЕТ, эти тексты только "
            "наблюдаются (как модель оценивает саркастичные vs обычные заголовки). "
            "Группы ru_manual_sarcasm / ru_manual_control: вручную написанные русские "
            "тексты в стиле проекта; поле expected — класс (норм/так себе/хуйня), "
            "который отражает РЕАЛЬНУЮ ситуацию, а не буквальный смысл слов "
            "(саркастичная похвала плохой ситуации => expected=huyня/так себе); "
            "поле note — пояснение. ru_manual_control — искренние (не саркастичные) "
            "позитивные тексты для контроля ложных срабатываний."
        ),
        "source": {
            "name": "News Headlines Dataset for Sarcasm Detection (v1)",
            "author": "Rishabh Misra",
            "repo": "https://github.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection",
            "raw_url": "https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json",
            "paper": "Misra, Rishabh, and Prahal Arora. 'Sarcasm Detection using News Headlines' (2019)",
            "license": (
                "В репозитории нет файла LICENSE (проверено, отдаёт 404). "
                "Данные собраны с TheOnion (саркастические) и HuffPost (обычные). "
                "Здесь используется подвыборка 200 заголовков только для исследовательской "
                "оценки, сырой файл сохранён в data_raw_sarcasm/."
            ),
            "local_raw_copy": "data_raw_sarcasm/Sarcasm_Headlines_Dataset.json",
            "sample": "100 sarcastic + 100 non-sarcastic, deterministic seed 42, headline <= 180 chars",
            "full_stats": "13634 sarcastic + 14985 non-sarcastic = 28619 records",
        },
        "items": items,
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} with {len(items)} items "
          f"({len(pick_sarc)} en sarcastic, {len(pick_norm)} en normal, "
          f"{len(RU_SARCASM)} ru sarcasm, {len(RU_CONTROL)} ru control)")


if __name__ == "__main__":
    main()
