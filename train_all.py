#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Единый скрипт пересборки проекта после изменения датасета.

    python train_all.py             # NB + server BGE + все browser-головы + калибровка
    python train_all.py --skip-ml   # только NB (без torch)

Порядок важен: датасет -> NB -> server head -> browser heads -> калибровка -> тесты.
Сервер подхватывает новые головы по mtime без перезапуска; для Pages нужно
скопировать web/ в ветку gh-pages (см. CONTRIBUTING.md).
"""

import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))

BROWSER_MODELS = [
    ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "", "web/head.json"),
    ("BAAI/bge-m3", "", "web/head_bge_m3.json"),
    ("intfloat/multilingual-e5-small", "query: ", "web/head_tiny.json"),
]


def run(cmd, env=None, skip_ml=False):
    print("+", " ".join(cmd))
    e = dict(os.environ, PYTHONIOENCODING="utf-8")
    if env:
        e.update(env)
    subprocess.run(cmd, cwd=BASE, env=e, check=True)


def main():
    skip_ml = "--skip-ml" in sys.argv
    run([sys.executable, "generate_data.py", "0"])
    run([sys.executable, "eskobar.py", "--train"])
    if not skip_ml:
        run([sys.executable, "train_bge_head.py"])
        for model, prefix, head_rel in BROWSER_MODELS:
            run([sys.executable, "eval_browser.py", "--final"],
                env={"ESCOBAR_BROWSER_MODEL": model, "ESCOBAR_PREFIX": prefix})
            # eval_browser пишет browser_head.json; раскладываем по именам.
            os.replace(os.path.join(BASE, "browser_head.json"), os.path.join(BASE, head_rel))
        run([sys.executable, "train_mlp_heads.py"])
        run([sys.executable, "calibrate_heads.py"])
        # browser_head.json/.npz держим в sync с ОТКАЛИБРОВАННОЙ lite-головой
        # (дефолт). Порядок важен: синхронизация после calibrate_heads.py,
        # иначе в browser_head.json останется старая температура.
        run([sys.executable, "-c",
             "import shutil; shutil.copyfile('web/head.json', 'browser_head.json')"])
        run([sys.executable, "-c",
             "import json, numpy as np; "
             "p = json.load(open('browser_head.json', encoding='utf-8')); "
             "np.savez('browser_head.npz', W=np.array(p['W'], dtype=np.float32), "
             "b=np.array(p['b'], dtype=np.float32), "
             "T=np.float32(p.get('temperature', 1.0)))"])
    run([sys.executable, "-m", "pytest", "tests/", "-q"])
    print("\nDone. Copy web/ to gh-pages to publish (see CONTRIBUTING.md).")


if __name__ == "__main__":
    main()
