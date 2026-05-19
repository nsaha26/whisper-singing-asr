import torch
import numpy as np
import time
from torch.utils.data import DataLoader
from jiwer import wer, cer
from models.whisper_lora import load_finetuned_model, load_base_model, load_processor
from training.train import ChunkedSingingDataset, DataCollatorSpeechSeq2SeqWithPadding

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_eval(eval_model, dataset, processor, label="Model"):
    eval_model.eval()
    data_collator          = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    loader                 = DataLoader(dataset, batch_size=4, collate_fn=data_collator)
    references, hypotheses = [], []

    for batch in loader:
        input_features = batch["input_features"].to(DEVICE)
        label_ids      = batch["labels"].clone()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        refs = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        with torch.no_grad():
            pred_ids = eval_model.generate(input_features=input_features)
        hyps = processor.batch_decode(pred_ids, skip_special_tokens=True)

        references.extend([r.lower().strip() for r in refs])
        hypotheses.extend([h.lower().strip() for h in hyps])

    score_wer = wer(references, hypotheses)
    score_cer = cer(references, hypotheses)
    print(f"\n{label}")
    print(f"  WER : {score_wer*100:.2f}%")
    print(f"  CER : {score_cer*100:.2f}%")
    return score_wer, score_cer


def profile_inference(eval_model, dataset, processor, num_samples=20, label="Model"):
    eval_model.eval()

    if torch.cuda.is_available():                   # ← guard for CPU
        torch.cuda.reset_peak_memory_stats()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    loader        = DataLoader(dataset, batch_size=1, collate_fn=data_collator)
    latencies     = []

    for i, batch in enumerate(loader):
        if i >= num_samples:
            break
        input_features = batch["input_features"].to(DEVICE)
        start = time.time()
        with torch.no_grad():
            eval_model.generate(input_features=input_features)
        latencies.append(time.time() - start)

    peak_vram = (
        torch.cuda.max_memory_allocated() / 1024**3
        if torch.cuda.is_available() else 0.0      # ← guard for CPU
    )
    avg_lat = np.mean(latencies) * 1000

    print(f"\n{label}")
    print(f"  Avg latency : {avg_lat:.1f} ms")
    print(f"  Peak VRAM   : {peak_vram:.2f} GB")
    return avg_lat, peak_vram


def compare():
    processor = load_processor()
    test_ds   = ChunkedSingingDataset("./chunks/test")

    print("=" * 40)
    print("BASELINE (zero-shot)")
    print("=" * 40)
    base_model = load_base_model()
    base_wer, base_cer = run_eval(
        base_model, test_ds, processor, label="Baseline"
    )
    profile_inference(base_model, test_ds, processor, label="Baseline")

    print("\n" + "=" * 40)
    print("LORA FINE-TUNED")
    print("=" * 40)
    lora_model = load_finetuned_model()
    lora_wer, lora_cer = run_eval(
        lora_model, test_ds, processor, label="LoRA"
    )
    profile_inference(lora_model, test_ds, processor, label="LoRA")

    print("\n" + "=" * 40)
    print("COMPARISON")
    print("=" * 40)
    print(f"  Baseline WER           : {base_wer*100:.2f}%")
    print(f"  LoRA WER               : {lora_wer*100:.2f}%")
    print(f"  Relative WER reduction : {(base_wer - lora_wer) / base_wer * 100:.1f}%")
    print()
    print(f"  Baseline CER           : {base_cer*100:.2f}%")
    print(f"  LoRA CER               : {lora_cer*100:.2f}%")
    print(f"  Relative CER reduction : {(base_cer - lora_cer) / base_cer * 100:.1f}%")


if __name__ == "__main__":
    compare()