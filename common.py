import json
from pathlib import Path
from random import Random


MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED = 42
TRAIN_TASKS = 500
SMOKE_TASKS = 16
GENERATIONS_PER_TASK = 4
MAX_NEW_TOKENS = 256
SAMPLE_TEMPERATURE = 0.8
SAMPLE_TOP_P = 0.95
SAMPLE_TOP_K = 0
COLLECTION_BATCH = 4
PREDICTION_BATCH = 16
DPO_BETA = 0.1
DPO_ABLATION_BETA = 0.3
GRPO_BETA = 0.0
DPO_LR = 5e-5
GRPO_LR = 2e-5
LORA_RANK = 16
LORA_ALPHA = 32
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROMPT = (
    "Solve the math problem in English. Show the key calculations in a few short lines. "
    "End with a separate line in the format #### <number>.\n\n"
    "Example problem: There are 6 boxes with 4 pens each. How many pens are there?\n"
    "Example solution: 6 * 4 = 24 pens.\n#### 24\n\n"
    "Problem: {question}"
)


def load_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_train(data_dir, count):
    rows = load_rows(Path(data_dir) / "train.jsonl")
    indexes = Random(SEED).sample(range(len(rows)), TRAIN_TASKS)
    return [rows[index] for index in indexes[:count]]


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def load_tokenizer():
    from transformers import AutoTokenizer


    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, padding_side="left")
    return tokenizer


def render_prompt(tokenizer, question):
    messages = [{"role": "user", "content": PROMPT.format(question=question)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_model(training=False, adapter="none"):
    import torch
    from transformers import AutoModelForCausalLM


    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if training and device == "cpu":
        raise RuntimeError("Для обучения нужна CUDA")
    dtype = torch.float32 if training or device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=dtype, attn_implementation="sdpa", device_map={"": device},
    )
    if adapter != "none":
        from peft import PeftModel


        model = PeftModel.from_pretrained(model, adapter)
    if not training:
        model.eval()
    return model


def generate_batch(model, tokenizer, prompts, samples=1):
    import torch


    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    options = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": samples > 1,
        "num_beams": 1,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if samples > 1:
        options.update(
            num_return_sequences=samples, temperature=SAMPLE_TEMPERATURE, top_p=SAMPLE_TOP_P, top_k=SAMPLE_TOP_K,
        )
    else:
        options.update(temperature=1.0, top_p=1.0, top_k=0, num_return_sequences=1)
    with torch.inference_mode():
        tokens = model.generate(**inputs, **options)[:, inputs.input_ids.shape[1]:]
    special_ids = set(tokenizer.all_special_ids)
    lengths = [sum(token not in special_ids for token in row) for row in tokens.tolist()]
    texts = tokenizer.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return list(zip(texts, lengths, strict=True))
