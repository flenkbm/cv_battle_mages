"""Прогон датасета штрихов через SigilRecognizer и статистика по классам.

Каждый запуск пишет снимок прогона в last.json (и дублирует его в .temp) и
сравнивает текущие значения с тем, что лежало в last.json от прошлого запуска:
улучшение — зелёным, ухудшение — красным.

Параметр --score выбирает, по каким confidence считать avg/med/min/max:
  ALL — лучший IoU штриха среди всех эталонов (что бы он ни выбрал);
  TP  — IoU штриха с эталоном его истинного класса (true positive).

score — доля верных распознаваний класса (ok / n), в процентах.
В конце строки флаг: V если score >= 40%, иначе X.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from handshaker.classes import Point3D
from sigils import SigilRecognizer

TEST_PATH = "new_test_user_shapes.json"
SNAPSHOT_DIR = Path(".temp")
LAST_PATH = Path("last.json")
GOOD_MARK = 0.70

# ANSI-цвета; на Windows включаем поддержку VT
if os.name == "nt":
    os.system("")
GREEN = "\033[92m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"

METRICS = ("n", "avg", "med", "min", "max", "ok", "wrong", "none", "score")
# для этих метрик рост — улучшение, для остальных — ухудшение
HIGHER_IS_BETTER = {"n", "avg", "med", "min", "max", "ok", "score"}


def class_key(name):
    """Имя группы из датасета -> ключ эталона (Half-Circle -> half_circle)."""
    return name.lower().replace("-", "_")


def median(values):
    """Медиана без внешних зависимостей."""
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def collect(rcg, mode):
    """Считает метрики по классам и матрицу ошибок (истинный -> предсказанный)."""
    with open(TEST_PATH, encoding="utf-8") as f:
        data = json.load(f)

    result = {}
    confusion = {}
    for group in data["groups"]:
        key = class_key(group["name"])
        values, ok, wrong, none = [], 0, 0, 0
        predicted = {}
        for shape in group["shapes"]:
            points = [Point3D(x, y, 0) for x, y in shape["points"]]
            scores = rcg.scores(points)
            if not scores:
                continue
            best = max(scores, key=scores.get)
            chosen = scores[best] if mode == "ALL" else scores.get(key, 0.0)
            values.append(chosen)
            if scores[best] < rcg.threshold:
                none += 1
                pred = "none"
            elif best == key:
                ok += 1
                pred = best
            else:
                wrong += 1
                pred = best
            predicted[pred] = predicted.get(pred, 0) + 1
        confusion[key] = predicted
        n = len(values)
        result[group["name"]] = {
            "n": n,
            "score": ok / n if n else 0.0,
            "avg": sum(values) / n if n else 0.0,
            "med": median(values),
            "min": min(values) if values else 0.0,
            "max": max(values) if values else 0.0,
            "ok": ok,
            "wrong": wrong,
            "none": none,
        }
    return result, confusion


def read_snapshot(path):
    """Читает last.json: {режим: снимок} (или {}, если файла нет/битый)."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def previous_snapshot(history, mode):
    """Прошлый прогон в том же режиме (ALL/TP) или None."""
    return history.get(mode)


def save_snapshot(history, mode, threshold, rows):
    """Пишет прогон в last.json под ключом режима и дублирует архив в .temp.

    last.json хранит последний прогон каждого режима отдельно, поэтому
    переключение ALL/TP не ломает сравнение. Копии в .temp — история прогонов.
    """
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "score": mode,
        "threshold": threshold,
        "classes": rows,
    }
    history[mode] = payload
    with open(LAST_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = SNAPSHOT_DIR / f"sigil-test-{stamp}-{mode}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return LAST_PATH, path


def colorize(text, metric, value, prev_value):
    """Зелёный при улучшении, красный при ухудшении относительно прошлого."""
    if prev_value is None or value == prev_value:
        return text
    better = value > prev_value if metric in HIGHER_IS_BETTER else value < prev_value
    return f"{GREEN if better else RED}{text}{RESET}"


def fmt(value, metric):
    if metric in ("n", "ok", "wrong", "none"):
        return f"{int(value):d}"
    if metric == "score":
        return f"{value * 100:5.1f}%"
    return f"{value:.3f}"


def print_confusion(confusion):
    """Матрица ошибок: строки — истинный класс, столбцы — во что распознался."""
    columns = list(confusion.keys()) + ["none"]
    widths = {col: max(len(col), 3) + 1 for col in columns}
    print()
    print("как распознались (строки — истинный класс, столбцы — предсказанный):")
    print(f"{'':14}" + "".join(col.rjust(widths[col]) for col in columns))
    for true_key, predicted in confusion.items():
        cells = []
        for col in columns:
            text = str(predicted.get(col, 0)).rjust(widths[col])
            cells.append(f"{BOLD}{text}{RESET}" if col == true_key else text)
        print(f"{true_key:14}" + "".join(cells))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--score", choices=("ALL", "TP"), default="TP",
                        help="ALL — лучший IoU среди всех эталонов, TP — по истинному классу")
    args = parser.parse_args(argv)

    rcg = SigilRecognizer()
    rows, confusion = collect(rcg, args.score)

    history = read_snapshot(LAST_PATH)
    prev = previous_snapshot(history, args.score)
    prev_rows = prev.get("classes") if prev else None

    header = f"{'class':12} {'n':>4} {'avg':>6} {'med':>6} {'min':>6} {'max':>6} " \
             f"{'ok':>5} {'wrong':>6} {'none':>5} {'score':>6} {'70%':>4}"
    print(f"score={args.score}  threshold={rcg.threshold}")
    if prev_rows:
        print(f"сравнение с {prev.get('timestamp')} (last.json, режим {args.score})")
    else:
        print(f"в last.json нет прогона в режиме {args.score} — это базовый прогон")
    print(header)

    for name, cur in rows.items():
        prev_row = prev_rows.get(name) if prev_rows else None
        cells = []
        for metric in METRICS:
            value = cur[metric]
            prev_value = prev_row.get(metric) if prev_row else None
            width = {"n": 4, "ok": 5, "wrong": 6, "none": 5, "score": 6}.get(metric, 6)
            cells.append(colorize(fmt(value, metric).rjust(width), metric, value, prev_value))
        mark = "V" if cur["score"] >= GOOD_MARK else "X"
        mark_col = GREEN if mark == "V" else RED
        print(f"{name:12} " + " ".join(cells) + f" {mark_col}{mark:>4}{RESET}")

    print_confusion(confusion)

    last_path, archive_path = save_snapshot(history, args.score, rcg.threshold, rows)
    print(f"снимок сохранён: {last_path}  (архив: {archive_path})")


if __name__ == "__main__":
    sys.exit(main())
