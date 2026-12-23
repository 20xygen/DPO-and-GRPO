import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

from common import DPO_ABLATION_BETA, DPO_BETA, DPO_LR, GENERATIONS_PER_TASK, GRPO_BETA, GRPO_LR
from common import LORA_ALPHA, LORA_RANK, MAX_NEW_TOKENS, MODEL_ID, MODEL_REVISION, SAMPLE_TEMPERATURE, SAMPLE_TOP_P, SEED
from common import load_rows, write_json, write_jsonl
from score import ANSWER_RE, compare, extract_answer, score


RUNS = ("base", "dpo", "grpo", "dpo_beta")
TEST_RUNS = RUNS[:3]
FIELDS = ("name", "method", "generations", "train_minutes", "dev_accuracy", "mean_answer_tokens")
ERROR_COUNT = 5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_metrics(rows, expected):
    if [row["id"] for row in rows] != [row["id"] for row in expected]:
        raise ValueError("ID в файле ответов не совпадают с входом")
    texts = [row["text"] for row in rows]
    if any(extract_answer(text) != row["answer"] for text, row in zip(texts, rows, strict=True)):
        raise ValueError("Поле answer не совпадает с числом в text")
    prefixes = [text[:match.start()].strip() for text in texts if (match := ANSWER_RE.search(text))]
    bare_answers = sum(not prefix for prefix in prefixes)
    no_calculation = sum(not re.search(r"\d", prefix) for prefix in prefixes)
    return {
        "num_answers": len(rows),
        "valid_format": len(prefixes),
        "bare_answer": bare_answers,
        "no_digits_before_answer": no_calculation,
        "valid_share": len(prefixes) / len(rows),
    }


def select_errors(reference, predictions):
    examples = []
    for row in reference:
        main = {name: predictions[name][row["id"]] for name in TEST_RUNS}
        wrong = [
            name for name in ("dpo", "grpo")
            if main[name]["answer"] is not None and not score([main[name]], [row])["correct"][row["id"]]
        ]
        if wrong:
            examples.append({
                "id": row["id"], "question": row["question"], "reference_solution": row["solution"],
                "reference_answer": row["answer"], "wrong_adapters": wrong,
                "responses": {name: item["text"] for name, item in main.items()},
            })
    ranked = sorted(examples, key=lambda row: len(row["wrong_adapters"]))
    dpo = [row for row in ranked if "dpo" in row["wrong_adapters"]][:2]
    selected = {row["id"] for row in dpo}
    grpo = [row for row in ranked if "grpo" in row["wrong_adapters"] and row["id"] not in selected][:2]
    selected.update(row["id"] for row in grpo)
    return (dpo + grpo + [row for row in ranked if row["id"] not in selected])[:ERROR_COUNT]


def plot_rewards(history, path):
    import matplotlib


    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


    points = [(row["step"], row["reward"]) for row in history if "reward" in row]
    steps, rewards = zip(*points, strict=True)
    smoothed = [mean(rewards[max(0, i - 9):i + 1]) for i in range(len(rewards))]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, rewards, color="#8fafd0", alpha=0.55, linewidth=1, label="За шаг")
    ax.plot(steps, smoothed, color="#204d76", linewidth=1.6, label="Средняя за 10 шагов")
    ax.set(xlabel="Шаг оптимизатора", ylabel="Средняя награда", ylim=(-0.03, 1.03))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def create_report(output, rows, details, comparisons, errors, collection, smoke):
    lines = [
        "# DPO и GRPO", "", "Барилов Денис Игоревич, Б05-326", "",
        "Предварительный отчет по тестовому запуску" if smoke else "Предварительный отчет по полному прогону", "",
        "## Настройки", "",
        f"Я использовал {MODEL_ID} ({MODEL_REVISION[:8]}) и LoRA с r={LORA_RANK} и alpha={LORA_ALPHA}. "
        f"Seed - {SEED}. Максимальная длина генерации - {MAX_NEW_TOKENS} токенов. На dev и тесте генерация жадная", "",
        f"Для каждого из {collection['tasks']} заданий train я сгенерировал по {GENERATIONS_PER_TASK} решения "
        f"с temperature={SAMPLE_TEMPERATURE} и top_p={SAMPLE_TOP_P}. Получилось {collection['mixed']} пар. "
        f"У {collection['all_correct']} задач все ответы верные, у {collection['all_incorrect']} все неверные", "",
        f"DPO: lr={DPO_LR:g}, beta={DPO_BETA:g}, 2 эпохи. В абляции beta={DPO_ABLATION_BETA:g}, остальные настройки те же. "
        f"GRPO: lr={GRPO_LR:g}, beta={GRPO_BETA:g}, награда 1 за правильное число после `####` и 0 в остальных случаях", "",
        f"Сбор пар для DPO и обучение GRPO получили одинаковый бюджет - {collection['generations']} генераций. "
        "Генерация для оценки в бюджет не входит", "",
        "## Результаты", "",
        "| Запуск | Генерации | Обучение, мин | Точность на dev | Средняя длина, токены |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['generations']} | {row['train_minutes']:.1f} | "
            f"{row['dev_accuracy']:.1%} | {row['mean_answer_tokens']:.1f} |"
        )
    lines.append("")
    for name in RUNS[1:]:
        item = details[name]
        diff = item["mcnemar"]
        lines.append(
            f"- {name} против base: {diff['delta'] * 100:+.1f} п.п., p={diff['p_value']:.3g}, "
            f"только {name} решил {diff['only_new']}, только base - {diff['only_base']}"
        )
    for label, diff in comparisons.items():
        lines.append(f"- {label}: {diff['delta'] * 100:+.1f} п.п., p={diff['p_value']:.3g}")
    lines.extend(["", "Кривая награды GRPO находится в `reward_curve.png`", "", "## Формат ответов и ошибки", ""])
    for name in TEST_RUNS:
        item = details[name]
        for split in ("dev", "test"):
            value = item[split]
            lines.append(
                f"- {name}, {split}: {value['valid_share']:.1%} ответов с числом после `####`, "
                f"без текста перед ним - {value['bare_answer']}, без цифр перед ним - {value['no_digits_before_answer']}"
            )
    error_ids = ", ".join(row["id"] for row in errors)
    lines.extend([
        "", "Счетчики показывают возможные случаи пропуска решения. Их нужно проверить по полным ответам", "",
        f"Примеры для разбора: {error_ids or 'в этом прогоне нет подходящих примеров'}. "
        "Условия, эталоны и ответы лежат в `error_examples.jsonl`. Разбор и выводы будут после просмотра ответов", "",
        "## Ресурсы", "",
        f"Сбор DPO-пар занял {collection['collection_minutes']:.1f} мин. "
        "Время обучения включает загрузку модели и подготовку тренера", "",
    ])
    for name in RUNS[1:]:
        stats = details[name]["training"]
        lines.append(
            f"- {name}: {stats['gpu']}, PyTorch {stats['torch']}, CUDA {stats['cuda']}, "
            f"пик выделенной памяти {stats['peak_allocated_gib']:.1f} ГиБ"
        )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(output, dev_path, test_path, smoke):
    dev = load_rows(dev_path)
    test = load_rows(test_path)
    collection = read_json(output / "collection.json")
    rows = []
    details = {}
    dev_scores = {}
    predictions = {}
    for name in RUNS:
        dev_answers = load_rows(output / f"dev_answers_{name}.jsonl")
        dev_stats = prediction_metrics(dev_answers, dev)
        dev_score = score(dev_answers, dev)
        dev_scores[name] = dev_score
        token_counts = load_rows(output / "logs" / f"dev_tokens_{name}.jsonl")
        if [row["id"] for row in token_counts] != [row["id"] for row in dev]:
            raise ValueError("ID в файле длин не совпадают с dev")
        training = dict(generations=0, train_minutes=0)
        details[name] = {"dev": dev_stats}
        if name != "base":
            training = read_json(output / "logs" / f"{name}_stats.json")
            if training["generations"] != collection["generations"]:
                raise ValueError(f"{name}: число генераций не совпадает с бюджетом")
            details[name].update(mcnemar=compare(dev_score, dev_scores["base"]), training=training)
        if name in TEST_RUNS:
            test_answers = load_rows(output / f"test_answers_{name}.jsonl")
            details[name]["test"] = prediction_metrics(test_answers, test)
            predictions[name] = {row["id"]: row for row in dev_answers}
        rows.append({
            "name": name, "method": "dpo" if name == "dpo_beta" else name,
            "generations": training["generations"], "train_minutes": round(training["train_minutes"], 3),
            "dev_accuracy": dev_score["accuracy"], "mean_answer_tokens": round(mean(row["tokens"] for row in token_counts), 3),
        })

    errors = select_errors(dev, predictions)
    comparisons = {
        f"GRPO против DPO при {collection['generations']} генерациях": compare(dev_scores["grpo"], dev_scores["dpo"]),
        f"DPO beta={DPO_ABLATION_BETA:g} против beta={DPO_BETA:g}": compare(dev_scores["dpo_beta"], dev_scores["dpo"]),
    }
    plot_rewards(read_json(output / "logs" / "grpo.json"), output / "reward_curve.png")
    with (output / "experiments.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "metrics.json", {**details, "comparisons": comparisons})
    write_jsonl(output / "error_examples.jsonl", errors)
    create_report(output, rows, details, comparisons, errors, collection, smoke)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev", type=Path, default=Path("data/dev.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/test_inputs.jsonl"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    summarize(args.output, args.dev, args.test, args.smoke)


if __name__ == "__main__":
    main()
