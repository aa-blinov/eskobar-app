#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Мердж новых размеченных примеров в living_data.json (с дедупликацией).
Использование: python add_living.py batch1.json [batch2.json ...]"""

import json
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).parent
LIVING = BASE_DIR / "living_data.json"


def main() -> None:
    data = json.loads(LIVING.read_text(encoding="utf-8"))
    existing = {d["text"].lower().strip() for d in data}
    added = 0
    for fname in sys.argv[1:]:
        batch = json.loads((BASE_DIR / fname).read_text(encoding="utf-8"))
        for e in batch:
            key = e["text"].lower().strip()
            if key not in existing:
                existing.add(key)
                data.append(e)
                added += 1
        print(f"{fname}: {len(batch)} примеров")
    LIVING.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Добавлено: {added} | всего living: {len(data)}")
    print("Распределение:", dict(Counter(d["label"] for d in data)))


if __name__ == "__main__":
    main()
