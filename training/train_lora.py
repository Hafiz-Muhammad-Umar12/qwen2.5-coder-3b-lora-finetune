from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType

# ======================
# Model
# ======================
model_name = "D:/Qwen2.5-Coder-3B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)

# ======================
# LoRA Config (IMPORTANT)
# ======================
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"]
)

model = get_peft_model(model, lora_config)

# ======================
# Dataset
# ======================
dataset = load_dataset(
    "json",
    data_files={"train": "D:/Qwen2.5-Coder-3B/dataset/agentic_dataset.jsonl"}
)["train"]

def format(example):
    text = f"""### Instruction:
{example['instruction']}

### Response:
{example['output']}"""
    return {"text": text}

dataset = dataset.map(format)

def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

dataset = dataset.map(tokenize)

# ======================
# Training Args
# ======================
training_args = TrainingArguments(
    output_dir="./lora-output",
    per_device_train_batch_size=1,
    num_train_epochs=1,
    logging_steps=1,
    save_steps=1,
    report_to="none",
    dataloader_num_workers=0,
    dataloader_pin_memory=False,
    disable_tqdm=False
)
# ======================
# Trainer
# ======================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
)

trainer.train()

# ======================
# Save LoRA model
# ======================
model.save_pretrained("./lora-model")
tokenizer.save_pretrained("./lora-model")

print("LORA TRAINING DONE 🚀")