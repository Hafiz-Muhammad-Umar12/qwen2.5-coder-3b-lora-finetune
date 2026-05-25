from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from datasets import load_dataset

# Model load
model_name = "D:/Qwen2.5-Coder-3B"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(model_name)

# Dataset load
dataset = load_dataset(
    "json",
    data_files="D:/Qwen2.5-Coder-3B/dataset/agentic_dataset.jsonl",
    split="train"
)

# Format function
def format_example(example):
    text = f"""
### Instruction:
{example['instruction']}

### Response:
{example['output']}
"""
    return {"text": text}

dataset = dataset.map(format_example)

# Tokenize
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256,
    )

tokenized_dataset = dataset.map(tokenize)

# Training args
training_args = TrainingArguments(
    output_dir="./test-output",
    per_device_train_batch_size=1,
    num_train_epochs=1,
    logging_steps=1,
    save_steps=5,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    ),
)

# Train
trainer.train()

# Save
model.save_pretrained("./test-model")

print("TRAINING SUCCESSFUL")