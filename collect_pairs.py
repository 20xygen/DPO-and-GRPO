import argparse
from pathlib import Path
from time import perf_counter

from common import COLLECTION_BATCH, GENERATIONS_PER_TASK, SEED, TRAIN_TASKS, batches
from common import generate_batch, load_model, load_tokenizer, render_prompt, select_train, write_json, write_jsonl
from score import is_correct


def build_pairs(rows):
    pairs = []
    counts = dict(mixed=0, all_correct=0, all_incorrect=0)
    for row in rows:
        correct = [text for text in row["solutions"] if is_correct(text, row["answer"])]
        incorrect = [text for text in row["solutions"] if not is_correct(text, row["answer"])]
        if correct and incorrect:
            pairs.append({"prompt": row["prompt"], "chosen": correct[0], "rejected": incorrect[0]})
            counts["mixed"] += 1
        elif correct:
            counts["all_correct"] += 1
        else:
            counts["all_incorrect"] += 1
    return pairs, counts


def collect(data_dir, output, train_size):
    from transformers import set_seed


    set_seed(SEED)
    started = perf_counter()
    tasks = select_train(data_dir, train_size)
    tokenizer = load_tokenizer()
    model = load_model()
    samples = []
    for batch in batches(tasks, COLLECTION_BATCH):
        prompts = [render_prompt(tokenizer, row["question"]) for row in batch]
        generated = generate_batch(model, tokenizer, prompts, samples=GENERATIONS_PER_TASK)
        for row, prompt, completions in zip(batch, prompts, batches(generated, GENERATIONS_PER_TASK), strict=True):
            samples.append({
                "id": row["id"], "prompt": prompt, "answer": row["answer"],
                "solutions": [text for text, _ in completions],
            })
    pairs, counts = build_pairs(samples)
    write_jsonl(output / "samples.jsonl", samples)
    write_jsonl(output / "pairs.jsonl", pairs)
    write_json(output / "collection.json", {
        "tasks": len(tasks), "generations": sum(len(row["solutions"]) for row in samples),
        "collection_minutes": (perf_counter() - started) / 60, **counts,
    })
    print(f"DPO: {len(pairs)} пар из {len(tasks)} задач", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int, choices=range(2, TRAIN_TASKS + 1, 2), default=TRAIN_TASKS, metavar="EVEN_N")
    args = parser.parse_args()
    collect(args.data, args.output, args.train_size)


if __name__ == "__main__":
    main()
