import torch
import torchaudio
import re
import os
import json
import numpy as np
from collections import Counter
from datasets import load_dataset, concatenate_datasets
from transformers import WhisperProcessor

SAMPLE_RATE = 16000
CHUNK_SEC   = 15

processor = WhisperProcessor.from_pretrained("openai/whisper-small")


def load_and_filter_dataset():
    dataset = load_dataset("jamendolyrics/jamendolyrics", split="test")
    print(f"Total samples: {len(dataset)}")

    clean_dataset = dataset.filter(
        lambda x: x["non_lexical"] == False and x["lyric_overlap"] == False
    )
    print(f"After filtering: {len(clean_dataset)} samples")
    print("Language distribution:", dict(Counter(clean_dataset["language"])))
    return clean_dataset


def split_dataset(clean_dataset):
    english_ds     = clean_dataset.filter(lambda x: x["language"] == "en")
    non_english_ds = clean_dataset.filter(lambda x: x["language"] != "en")

    eng_split  = english_ds.train_test_split(test_size=0.2, seed=42)
    test_songs = eng_split["test"]
    eng_train  = eng_split["train"]

    all_train_songs = concatenate_datasets([non_english_ds, eng_train])
    tv_split        = all_train_songs.train_test_split(test_size=0.15, seed=42)
    train_songs     = tv_split["train"]
    val_songs       = tv_split["test"]

    print(f"Train: {len(train_songs)} | Val: {len(val_songs)} | Test: {len(test_songs)}")
    return train_songs, val_songs, test_songs


def segment_song_to_chunks(sample):
    audio_decoder  = sample["audio"]
    words          = sample["words"]
    audio_samples  = audio_decoder.get_all_samples()
    waveform       = audio_samples.data
    orig_sr        = audio_samples.sample_rate

    if waveform.ndim > 1:
        waveform = waveform.mean(dim=0)
    if orig_sr != SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(orig_sr, SAMPLE_RATE)(waveform)

    total_samples = waveform.shape[0]
    chunk_samples = CHUNK_SEC * SAMPLE_RATE
    chunks        = []
    start         = 0

    while start < total_samples:
        end       = min(start + chunk_samples, total_samples)
        chunk_wav = waveform[start:end]

        if chunk_wav.shape[0] < SAMPLE_RATE * 3:
            break

        t_start     = start / SAMPLE_RATE
        t_end       = end   / SAMPLE_RATE
        chunk_words = [
            w["text"] for w in words
            if w.get("start", 0) >= t_start and w.get("start", 0) < t_end
        ]

        if len(chunk_words) < 3:
            start += chunk_samples
            continue

        chunk_text = " ".join(chunk_words).strip().lower()
        chunk_text = re.sub(r"\s+", " ", chunk_text).strip()

        if chunk_wav.shape[0] < chunk_samples:
            pad       = torch.zeros(chunk_samples - chunk_wav.shape[0])
            chunk_wav = torch.cat([chunk_wav, pad])

        input_features = processor(
            chunk_wav.numpy(),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt"
        ).input_features[0]

        labels = processor.tokenizer(
            chunk_text,
            add_special_tokens=True,
            truncation=True,
            max_length=448
        ).input_ids

        chunks.append({"input_features": input_features, "labels": labels})
        start += chunk_samples

    return chunks


def build_chunked_dataset_to_disk(hf_split, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    chunk_index = 0

    for song_idx, sample in enumerate(hf_split):
        print(f"  Processing song {song_idx + 1}/{len(hf_split)} ...", end="\r")
        try:
            chunks = segment_song_to_chunks(sample)
        except Exception as e:
            print(f"\n  Skipping song {song_idx} — {e}")
            continue

        for chunk in chunks:
            np.save(os.path.join(save_dir, f"feat_{chunk_index}.npy"),
                    chunk["input_features"].numpy())
            with open(os.path.join(save_dir, f"label_{chunk_index}.json"), "w") as f:
                json.dump(chunk["labels"], f)
            chunk_index += 1

        del chunks

    print(f"\n  Chunks saved: {chunk_index}")
    return chunk_index


if __name__ == "__main__":
    clean_ds                    = load_and_filter_dataset()
    train_songs, val_songs, test_songs = split_dataset(clean_ds)

    build_chunked_dataset_to_disk(train_songs, "./chunks/train")
    build_chunked_dataset_to_disk(val_songs,   "./chunks/val")
    build_chunked_dataset_to_disk(test_songs,  "./chunks/test")