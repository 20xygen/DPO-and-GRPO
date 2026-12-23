import argparse
from pathlib import Path

from common import PREDICTION_BATCH, batches, generate_batch, load_model, load_rows, load_tokenizer, render_prompt, write_jsonl
from score import extract_answer


def predict(adapter, input_path, output_path, token_counts=None):
    rows = load_rows(input_path)
    tokenizer = load_tokenizer()
    model = load_model(adapter=adapter)
    predictions = []
    lengths = []
    for batch in batches(rows, PREDICTION_BATCH):
        prompts = [render_prompt(tokenizer, row["question"]) for row in batch]
        generated = generate_batch(model, tokenizer, prompts)
        for row, (text, length) in zip(batch, generated, strict=True):
            predictions.append({"id": row["id"], "text": text, "answer": extract_answer(text)})
            lengths.append({"id": row["id"], "tokens": length})
        if len(predictions) % (8 * PREDICTION_BATCH) == 0 or len(predictions) == len(rows):
            print(f"{output_path.name}: {len(predictions)}/{len(rows)}", flush=True)
    if token_counts is not None:
        write_jsonl(token_counts, lengths)
    write_jsonl(output_path, predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-counts", type=Path)
    args = parser.parse_args()
    predict(args.adapter, args.input, args.output, args.token_counts)


if __name__ == "__main__":
    main()
