import torch
import os
import json
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from torch.utils.data import Dataset, DataLoader
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperProcessor
from models.whisper_lora import load_base_model, apply_lora, load_processor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ChunkedSingingDataset(Dataset):
    def __init__(self, chunk_dir):
        self.chunk_dir = chunk_dir
        self.indices   = sorted([
            int(f.replace("feat_", "").replace(".npy", ""))
            for f in os.listdir(chunk_dir) if f.startswith("feat_")
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i        = self.indices[idx]
        features = np.load(os.path.join(self.chunk_dir, f"feat_{i}.npy"))
        with open(os.path.join(self.chunk_dir, f"label_{i}.json")) as f:
            labels = json.load(f)
        return {"input_features": torch.tensor(features), "labels": labels}


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]):
        input_features = torch.stack([
            f["input_features"].detach().clone()
            if isinstance(f["input_features"], torch.Tensor)
            else torch.tensor(f["input_features"])
            for f in features
        ])
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]
        return {"input_features": input_features, "labels": labels}


def train():
    processor     = load_processor()
    model         = load_base_model()
    model         = apply_lora(model)
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    train_ds = ChunkedSingingDataset("./chunks/train")
    val_ds   = ChunkedSingingDataset("./chunks/val")

    print(f"Train chunks: {len(train_ds)} | Val chunks: {len(val_ds)}")

    training_args = Seq2SeqTrainingArguments(
        output_dir                  = "./whisper-lora-singing-v2",
        per_device_train_batch_size = 4,
        per_device_eval_batch_size  = 4,
        gradient_accumulation_steps = 4,
        learning_rate               = 1e-4,
        num_train_epochs            = 15,
        warmup_steps                = 50,
        eval_strategy               = "epoch",
        save_strategy               = "epoch",
        logging_steps               = 10,
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        greater_is_better           = False,
        predict_with_generate       = False,
        fp16                        = torch.cuda.is_available(),
        report_to                   = "none",
        dataloader_num_workers      = 0,
        remove_unused_columns       = False,        # ← fix for decoder conflict
    )

    trainer = Seq2SeqTrainer(
        model         = model,
        args          = training_args,
        train_dataset = train_ds,
        eval_dataset  = val_ds,
        data_collator = data_collator,
    )

    trainer.train()
    model.save_pretrained("./whisper-lora-singing-final")
    processor.save_pretrained("./whisper-lora-singing-final")
    print("Model saved to ./whisper-lora-singing-final")


if __name__ == "__main__":
    train()