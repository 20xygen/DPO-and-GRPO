import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from common import SMOKE_TASKS, TRAIN_TASKS, load_rows, write_jsonl


PROJECT = Path(__file__).resolve().parent
STAGES = ("all", "base", "pairs", "dpo", "grpo", "ablation", "report", "pack")
METHODS = {"dpo": "dpo", "grpo": "grpo", "ablation": "dpo_beta"}
SMOKE_EVAL_ROWS = 16


def run(script, *args, gpu):
    print(f"\n[GPU {gpu}] {script} {' '.join(map(str, args))}", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    subprocess.run([sys.executable, "-u", str(PROJECT / script), *map(str, args)], check=True, env=env)


def predict_if_needed(output, name, split, source, gpu):
    adapter = "none" if name == "base" else str(output / "adapters" / name)
    predictions = output / f"{split}_answers_{name}.jsonl"
    counts = output / "logs" / f"dev_tokens_{name}.jsonl"
    if predictions.exists() and (split == "test" or counts.exists()):
        return
    args = ["--adapter", adapter, "--input", source, "--output", predictions]
    if split == "dev":
        args += ["--token-counts", counts]
    run("predict.py", *args, gpu=gpu)


def zip_files(path, root, files):
    temporary = path.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for file in sorted(files):
            archive.write(file, file.relative_to(root))
    temporary.replace(path)


def pack(output, smoke=False):
    excluded = {"inputs", "trainer"}
    files = [
        path for path in output.rglob("*")
        if path.is_file() and path.relative_to(output).parts[0] not in excluded and path.suffix != ".tmp"
    ]
    if not files:
        return
    zip_files(output.with_suffix(".zip"), output, files)
    if not smoke:
        for name in ("dpo", "grpo"):
            root = output / "adapters" / name
            weights = root / "adapter_model.safetensors"
            config = root / "adapter_config.json"
            if weights.is_file() and config.is_file():
                zip_files(output.parent / f"{name}-adapter.zip", root, (weights, config))


def execute(stage, data, output, smoke, gpus):
    if stage == "pack":
        pack(output, smoke)
        return
    output.mkdir(parents=True, exist_ok=True)
    train_size = SMOKE_TASKS if smoke else TRAIN_TASKS
    dev = data / "dev.jsonl"
    test = data / "test_inputs.jsonl"
    if smoke:
        for source in (dev, test):
            write_jsonl(output / "inputs" / source.name, load_rows(source)[:SMOKE_EVAL_ROWS])
        dev, test = (output / "inputs" / path.name for path in (dev, test))

    def evaluate(name, gpu):
        predict_if_needed(output, name, "dev", dev, gpu)
        if name != "dpo_beta":
            predict_if_needed(output, name, "test", test, gpu)

    def collect(gpu):
        if not (output / "collection.json").exists():
            run("collect_pairs.py", "--data", data, "--output", output, "--train-size", train_size, gpu=gpu)

    def train_and_evaluate(name, gpu):
        if not (output / "logs" / f"{name}_stats.json").exists():
            run("train.py", name, "--data", data, "--output", output, "--train-size", train_size, gpu=gpu)
        evaluate(name, gpu)

    def run_dpo(gpu):
        train_and_evaluate("dpo", gpu)
        train_and_evaluate("dpo_beta", gpu)

    first_gpu = gpus[0]
    if stage == "all" and len(gpus) == 2:
        second_gpu = gpus[1]
        with ThreadPoolExecutor(max_workers=2) as pool:
            baseline = pool.submit(evaluate, "base", second_gpu)
            collect(first_gpu)
            dpo = pool.submit(run_dpo, first_gpu)
            baseline.result()
            train_and_evaluate("grpo", second_gpu)
            dpo.result()
    else:
        if stage in ("all", "base"):
            evaluate("base", first_gpu)
        if stage in ("all", "pairs", *METHODS):
            collect(first_gpu)
        for step, name in METHODS.items():
            if stage in ("all", step):
                train_and_evaluate(name, first_gpu)

    if stage in ("all", "report"):
        args = ["--output", output, "--dev", dev, "--test", test]
        if smoke:
            args.append("--smoke")
        run("analyze.py", *args, gpu=first_gpu)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--data", type=Path, default=PROJECT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    default_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    parser.add_argument("--gpus", default=default_gpu, help="Одна карта или две через запятую, например 0,1")
    args = parser.parse_args()
    gpus = tuple(device.strip() for device in args.gpus.split(","))
    if len(gpus) > 2 or not all(gpus) or len(set(gpus)) != len(gpus):
        parser.error("--gpus должен содержать один или два разных идентификатора")
    output = args.output.resolve()
    try:
        execute(args.stage, args.data.resolve(), output, args.smoke, gpus)
    finally:
        if args.stage != "pack":
            pack(output, args.smoke)


if __name__ == "__main__":
    main()
