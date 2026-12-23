import argparse
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

from common import DPO_ABLATION_BETA, DPO_BETA, DPO_LR, GENERATIONS_PER_TASK, GRPO_BETA, GRPO_LR
from common import LORA_ALPHA, LORA_RANK, LORA_TARGETS, MAX_NEW_TOKENS, MODEL_REVISION
from common import SAMPLE_TEMPERATURE, SAMPLE_TOP_K, SAMPLE_TOP_P, SEED, TRAIN_TASKS
from common import load_model, load_rows, load_tokenizer, render_prompt, select_train, write_json
from score import is_correct


DPO_EPOCHS = 2
DPO_BATCH = 2
DPO_ACCUMULATION = 2
GRPO_BATCH = 4
GRPO_ACCUMULATION = 2
GRPO_GENERATIONS_PER_STEP = GRPO_BATCH * GRPO_ACCUMULATION
FP16_INITIAL_SCALE = 128.0


def score_completions(completions, reference_answer):
    return [float(is_correct(text, answer)) for text, answer in zip(completions, reference_answer, strict=True)]


def train(method, data_dir, output, train_size):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback, set_seed
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer


    class OptimizerUpdates(TrainerCallback):
        skipped_steps = 0

        def on_step_end(self, args, state, control, optimizer, **kwargs):
            self.skipped_steps += int(getattr(optimizer, "step_was_skipped", False))


    if torch.cuda.device_count() != 1:
        raise RuntimeError("Выберите один видимый GPU, например CUDA_VISIBLE_DEVICES=0")
    collection = json.loads((output / "collection.json").read_text(encoding="utf-8"))
    budget = collection["generations"]
    if collection["tasks"] != train_size or budget != train_size * GENERATIONS_PER_TASK:
        raise ValueError("Размер обучающей выборки не совпадает с собранными генерациями")

    set_seed(SEED)
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = load_tokenizer()
    model = load_model(training=True)
    peft_config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    trainer_args = dict(
        output_dir=str(output / "trainer" / method), seed=SEED, data_seed=SEED,
        fp16=True, bf16=False, activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        logging_steps=1, logging_nan_inf_filter=False, save_strategy="no", report_to="none",
    )

    generated_by_task = Counter()

    def exact_match_reward(completions, reference_answer, task_id, **kwargs):
        generated_by_task.update(task_id)
        return score_completions(completions, reference_answer)

    if method == "grpo":
        tasks = select_train(data_dir, train_size)
        dataset = Dataset.from_list([
            {"prompt": render_prompt(tokenizer, row["question"]), "reference_answer": row["answer"], "task_id": row["id"]}
            for row in tasks
        ])
        if budget % GRPO_GENERATIONS_PER_STEP:
            raise ValueError("Бюджет должен делиться на число решений за шаг GRPO")
        beta = GRPO_BETA
        config = GRPOConfig(
            **trainer_args, learning_rate=GRPO_LR, beta=beta,
            per_device_train_batch_size=GRPO_BATCH, gradient_accumulation_steps=GRPO_ACCUMULATION,
            max_steps=budget // GRPO_GENERATIONS_PER_STEP, generation_batch_size=GRPO_GENERATIONS_PER_STEP,
            num_generations=GENERATIONS_PER_TASK, num_iterations=1, shuffle_dataset=True,
            temperature=SAMPLE_TEMPERATURE, top_p=SAMPLE_TOP_P, top_k=SAMPLE_TOP_K,
            max_completion_length=MAX_NEW_TOKENS, use_vllm=False, remove_unused_columns=False,
            loss_type="grpo", scale_rewards="group",
        )
        trainer = GRPOTrainer(
            model=model, args=config, processing_class=tokenizer, train_dataset=dataset,
            reward_funcs=exact_match_reward, peft_config=peft_config,
        )
    else:
        pairs = load_rows(output / "pairs.jsonl")
        if not pairs:
            raise ValueError("Собрано 0 DPO-пар")
        beta = DPO_ABLATION_BETA if method == "dpo_beta" else DPO_BETA
        config = DPOConfig(
            **trainer_args, beta=beta, learning_rate=DPO_LR, num_train_epochs=DPO_EPOCHS,
            per_device_train_batch_size=DPO_BATCH, gradient_accumulation_steps=DPO_ACCUMULATION,
            max_length=None, loss_type=["sigmoid"],
        )
        trainer = DPOTrainer(
            model=model, args=config, processing_class=tokenizer,
            train_dataset=Dataset.from_list(pairs), peft_config=peft_config,
        )

    updates = OptimizerUpdates()
    trainer.add_callback(updates)
    scaler = trainer.accelerator.scaler
    if scaler is not None:
        scaler.load_state_dict({**scaler.state_dict(), "scale": FP16_INITIAL_SCALE})
    trainer.train()
    if method == "grpo" and generated_by_task != Counter({row["id"]: GENERATIONS_PER_TASK for row in tasks}):
        raise RuntimeError(f"GRPO: ожидалось {budget} генераций, получено {generated_by_task.total()} по {len(generated_by_task)} задачам")
    history = trainer.state.log_history
    if not all(math.isfinite(entry["loss"]) for entry in history if "loss" in entry):
        raise RuntimeError("Лосс обучения содержит NaN или Inf")
    applied_steps = trainer.state.global_step - updates.skipped_steps
    lora_weights = [weight.detach() for name, weight in trainer.model.named_parameters() if ".lora_B." in name]
    if not applied_steps or not any(weight.count_nonzero().item() for weight in lora_weights):
        reward_note = " Проверьте долю групп с одинаковой наградой в логах GRPO." if method == "grpo" else ""
        raise RuntimeError(f"{method}: веса LoRA не изменились, пропущено шагов FP16: {updates.skipped_steps}.{reward_note}")

    minutes = (perf_counter() - started) / 60
    adapter_dir = output / "adapters" / method
    trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
    adapter_config = adapter_dir / "adapter_config.json"
    peft_metadata = json.loads(adapter_config.read_text(encoding="utf-8"))
    peft_metadata["revision"] = MODEL_REVISION
    write_json(adapter_config, peft_metadata)
    write_json(output / "logs" / f"{method}.json", history)
    write_json(output / "logs" / f"{method}_stats.json", {
        "generations": generated_by_task.total() if method == "grpo" else budget,
        "train_minutes": minutes, "beta": beta, "optimizer_steps": trainer.state.global_step,
        "applied_optimizer_steps": applied_steps, "skipped_optimizer_steps": updates.skipped_steps,
        "fp16_initial_scale": FP16_INITIAL_SCALE if scaler is not None else None,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024 ** 3,
    })
    print(f"{method}: обновлений оптимизатора {applied_steps}, пропущено FP16-шагов {updates.skipped_steps}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("dpo", "grpo", "dpo_beta"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int, choices=range(2, TRAIN_TASKS + 1, 2), default=TRAIN_TASKS, metavar="EVEN_N")
    args = parser.parse_args()
    train(args.method, args.data, args.output, args.train_size)


if __name__ == "__main__":
    main()
