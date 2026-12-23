# DPO и GRPO

Барилов Денис Игоревич, Б05-326

Дообучение Qwen3.5-0.8B на задачах GSM8K. Основные запуски DPO и GRPO используют по 2000 генераций на одних и тех же 500 задачах train. Для абляции я меняю beta в DPO с 0.1 на 0.3 и использую те же пары. На dev и тесте у трех моделей один промпт и жадная генерация до 256 токенов

Точность на dev: 38.3% у базы, 38% у DPO и 56% у GRPO. Результаты экспериментов лежат в [experiments.csv](experiments.csv), разбор и выводы - в [report.md](report.md)

## Kaggle

1. Создать приватный Dataset из `kaggle_dpo_grpo.zip` и добавить его через Add Input
2. Импортировать `kaggle_run.ipynb` как ноутбук, выбрать GPU T4 x2 и включить Internet. При одной T4 этапы идут последовательно
3. Оставить `SMOKE = True` для короткой проверки. Для полного прогона изменить на `False` и выполнить ячейку запуска еще раз
4. Выполнить последнюю ячейку и скачать `results.zip` по ссылке. В нем есть адаптеры, метрики, ответы, график и примеры ошибок. Для GitHub Release отдельно сохраняются `dpo-adapter.zip` и `grpo-adapter.zip`

При `STAGE = "all"` сбор пар и оценка базовой модели могут идти одновременно. После сбора пар первая карта обучает и оценивает DPO и его абляцию, вторая после оценки базовой модели запускает GRPO. Отчет и архив собираются после завершения обоих процессов

Для нескольких сессий выбираем этап в `STAGE`: `base`, `pairs`, `dpo`, `grpo`, `ablation` или `report`. Между сессиями можно прикрепить предыдущий `results.zip` как приватный Input и задать в `RESTORE` путь к архиву или к его распакованной папке. Готовые этапы пропускаются. Если обучение прервалось посередине, этот этап запускается заново

## Запуск на одной T4

Python 3.11+, PyTorch с CUDA из среды Colab или Kaggle. Веса модели загружаются с Hugging Face и закреплены по ревизии в `common.py`. Данные нужно положить в локальную папку `data`, в git они игнорируются

```bash
mkdir -p data
source=https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw04_dpo_grpo
for file in train.jsonl dev.jsonl test_inputs.jsonl; do
  curl -fL "$source/data/$file" -o "data/$file"
done
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
python run.py --stage all --output runs/results
```

Ту же команду можно выполнить по этапам:

```bash
python run.py --stage base --output runs/results
python run.py --stage pairs --output runs/results
python run.py --stage dpo --output runs/results
python run.py --stage grpo --output runs/results
python run.py --stage ablation --output runs/results
python run.py --stage report --output runs/results
```

`base` оценивает модель без адаптера. `pairs` собирает пары, `dpo` и `grpo` обучают адаптеры и оценивают их на dev и тесте. `ablation` обучает второй вариант DPO и оценивает его на dev. `report` собирает метрики, кривую награды, черновик отчета и пять примеров для разбора

## Предсказания

`--adapter` принимает папку распакованного адаптера или ID адаптера на Hugging Face. Для базовой модели используется `--adapter none`

Адаптеры опубликованы в [релизе adapters-v1](https://github.com/20xygen/DPO-and-GRPO/releases/tag/adapters-v1)

- [DPO - dpo-adapter.zip](https://github.com/20xygen/DPO-and-GRPO/releases/download/adapters-v1/dpo-adapter.zip)
- [GRPO - grpo-adapter.zip](https://github.com/20xygen/DPO-and-GRPO/releases/download/adapters-v1/grpo-adapter.zip)

Для проверки на одной T4 установите зависимости и скачайте данные по инструкции выше. Скачайте оба адаптера из релиза и распакуйте их. В примере новые ответы сохраняются в `runs/recheck`. В `--input` можно передать и подвыборку `data/test_inputs.jsonl` с теми же полями `id` и `question`

```bash
python -m zipfile -e dpo-adapter.zip runs/recheck/dpo
python -m zipfile -e grpo-adapter.zip runs/recheck/grpo
python predict.py --adapter none --input data/test_inputs.jsonl --output runs/recheck/test_answers_base.jsonl
python predict.py --adapter runs/recheck/dpo --input data/test_inputs.jsonl --output runs/recheck/test_answers_dpo.jsonl
python predict.py --adapter runs/recheck/grpo --input data/test_inputs.jsonl --output runs/recheck/test_answers_grpo.jsonl
```

Если run.py уже отработал, сравнение GRPO с базой на dev можно повторить так

```bash
python score.py --pred runs/results/dev_answers_grpo.jsonl --ref data/dev.jsonl --base runs/results/dev_answers_base.jsonl
```
