# Qwen2.5-Coder-3B Agentic Fine-Tuning

This project provides a comprehensive pipeline for fine-tuning the **Qwen2.5-Coder-3B** model to enhance its instruction-following and agentic capabilities. It supports both full Supervised Fine-Tuning (SFT) and Parameter-Efficient Fine-Tuning (PEFT) using LoRA.

## 🚀 Overview

The goal of this project is to take the powerful Qwen2.5-Coder-3B base model and adapt it for specific agentic workflows using a custom instruction-based dataset.

### Key Features
- **Dual Training Modes**: Supports both standard Fine-Tuning and LoRA (Low-Rank Adaptation).
- **Optimized for Coding/Agents**: Leverages the Qwen2.5-Coder architecture, which is state-of-the-art for open-source code LLMs.
- **Customizable Pipeline**: Easily swap datasets or adjust training hyperparameters.
- **Hugging Face Integration**: Built on top of `transformers`, `peft`, and `datasets`.

## 🛠️ Tech Stack

- **Base Model**: [Qwen2.5-Coder-3B](https://huggingface.co/Qwen/Qwen2.5-Coder-3B)
- **Frameworks**: PyTorch, Hugging Face Transformers
- **Efficiency**: PEFT (LoRA) for reduced VRAM usage
- **Data Handling**: Hugging Face Datasets

## 📂 Project Structure

- `training/`: Contains the core training scripts.
  - `train.py`: Standard Supervised Fine-Tuning (SFT) script.
  - `train_lora.py`: Efficient fine-tuning using LoRA.
- `dataset/`: Storage for training data.
  - `agentic_dataset.jsonl`: The instruction-response dataset used for training.
- `lora-output/` / `test-output/`: Directories for checkpoints and logging.
- `lora-model/` / `test-model/`: Final saved model weights.

## ⚙️ Getting Started

### Prerequisites

Ensure you have the following libraries installed:

```bash
pip install torch transformers datasets peft accelerate
```

### Training

#### 1. LoRA Fine-Tuning (Recommended)
LoRA allows you to fine-tune the model with significantly less memory.

```bash
python training/train_lora.py
```

#### 2. Full Fine-Tuning
For full parameter updates (requires more VRAM):

```bash
python training/train.py
```

## 📊 Dataset Format

The project uses a JSONL format for training data. Each entry should follow this structure:

```json
{"instruction": "Your task description", "output": "The expected agent response"}
```

## 📜 License

This project follows the licensing terms of the base Qwen2.5-Coder model. Please refer to the [Qwen2.5-Coder License](https://huggingface.co/Qwen/Qwen2.5-Coder-3B/blob/main/LICENSE) for more details.

---
*Developed for enhancing Agentic AI capabilities.*
