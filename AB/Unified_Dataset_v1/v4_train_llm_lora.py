import os
import sys
import json
import math
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model

BASE_MODEL_DIR = Path("E:/KLTN/AB/MODELS/Qwen2.5-0.5B-Instruct")
DATA_DIR = Path("E:/KLTN/AB/DATASETS/llm_emotion_finetune")
TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"
OUTPUT_LORA_DIR = Path("E:/KLTN/AB/MODELS/Qwen2.5-0.5B-Emotion-LoRA")
OUTPUT_LORA_DIR.mkdir(parents=True, exist_ok=True)

# Training Hyperparameters
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 4
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
MAX_SEQ_LEN = 480
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

class EmotionChatDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_len: int = 480):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_len = max_len

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line.strip()))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        messages = item["messages"]

        # Prompt part: system + user
        prompt_msgs = messages[:-1]
        assistant_msg = messages[-1]

        prompt_str = self.tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_str = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

        prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        full_ids = self.tokenizer.encode(full_str, add_special_tokens=False)

        # Truncate if exceeds max_len
        if len(full_ids) > self.max_len:
            full_ids = full_ids[:self.max_len]

        # Labels: mask prompt tokens with -100 so loss is only computed on assistant JSON response
        labels = [-100] * len(full_ids)
        prompt_len = min(len(prompt_ids), len(full_ids))
        for i in range(prompt_len, len(full_ids)):
            labels[i] = full_ids[i]

        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }

def collate_fn(batch, pad_token_id):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids_list = []
    labels_list = []
    attention_masks = []

    for b in batch:
        inp = b["input_ids"]
        lab = b["labels"]
        pad_len = max_len - len(inp)

        padded_inp = torch.cat([inp, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        padded_lab = torch.cat([lab, torch.full((pad_len,), -100, dtype=torch.long)])
        mask = torch.cat([torch.ones(len(inp), dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])

        input_ids_list.append(padded_inp)
        labels_list.append(padded_lab)
        attention_masks.append(mask)

    return {
        "input_ids": torch.stack(input_ids_list),
        "attention_mask": torch.stack(attention_masks),
        "labels": torch.stack(labels_list)
    }

def main():
    print("=" * 70)
    print("KHỞI CHẠY HUẤN LUYỆN LORA QWEN2.5-0.5B NHẬN DIỆN CẢM XÚC SÁCH NÓI")
    print(f"Base Model: {BASE_MODEL_DIR}")
    print(f"Train set:  {TRAIN_FILE}")
    print(f"Output:     {OUTPUT_LORA_DIR}")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Nạp Tokenizer
    print("\n1. Nạp Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Nạp Base Model
    print("\n2. Nạp Base Model Qwen2.5-0.5B-Instruct...")
    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR),
        dtype=torch.float16,
        local_files_only=True,
        device_map={"": device}
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    # 3. Khởi tạo LoRA Adapter
    print("\n3. Khởi tạo LoRA Configuration...")
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()

    # 4. Chuẩn bị DataLoader
    print("\n4. Nạp dữ liệu Train & Validation...")
    train_ds = EmotionChatDataset(TRAIN_FILE, tokenizer, max_len=MAX_SEQ_LEN)
    val_ds = EmotionChatDataset(VAL_FILE, tokenizer, max_len=MAX_SEQ_LEN)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    )

    print(f"Số mẫu Train: {len(train_ds)} | Số batches: {len(train_loader)}")
    print(f"Số mẫu Val:   {len(val_ds)} | Số batches: {len(val_loader)}")

    # 5. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_training_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * NUM_EPOCHS
    warmup_steps = int(total_training_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_training_steps)

    # 6. Training Loop
    print("\n--- BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN LORA ---")
    best_val_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        step_count = 0
        t0 = time.time()
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / GRAD_ACCUM_STEPS
            loss_val = loss.item() * GRAD_ACCUM_STEPS
            loss.backward()
            del outputs, loss, batch

            total_loss += loss_val
            step_count += 1

            if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if (step + 1) % 50 == 0:
                elapsed = time.time() - t0
                vram_used = torch.cuda.memory_reserved(0) / 1024**2 if torch.cuda.is_available() else 0
                avg_l = total_loss / step_count
                lr_curr = scheduler.get_last_lr()[0]
                print(f"[Epoch {epoch}/{NUM_EPOCHS} | Step {step+1}/{len(train_loader)}] Loss: {avg_l:.4f} | LR: {lr_curr:.2e} | VRAM: {vram_used:.0f}MB | Time: {elapsed:.1f}s", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if (step + 1) % 100 == 0:
                ckpt_dir = OUTPUT_LORA_DIR / "checkpoint_latest"
                model.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))
                print(f"   [Checkpoint] Đã lưu checkpoint định kỳ tại: {ckpt_dir}", flush=True)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for v_batch in val_loader:
                v_batch = {k: v.to(device) for k, v in v_batch.items()}
                v_out = model(**v_batch)
                val_loss += v_out.loss.item()
                del v_out, v_batch
        val_loss /= max(len(val_loader), 1)

        print(f"\n>>> [Hết Epoch {epoch}] Train Loss: {total_loss/step_count:.4f} | Val Loss: {val_loss:.4f} <<<")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"-> Lưu best LoRA weights mới tại: {OUTPUT_LORA_DIR} (Val Loss: {val_loss:.4f})")
            model.save_pretrained(str(OUTPUT_LORA_DIR))
            tokenizer.save_pretrained(str(OUTPUT_LORA_DIR))

    print("\n" + "=" * 70)
    print("HOÀN TẤT HUẤN LUYỆN LORA QWEN2.5-0.5B!")
    print(f"Best LoRA Model đã lưu tại: {OUTPUT_LORA_DIR}")
    print("=" * 70)

if __name__ == "__main__":
    main()
