## Whisper Singing ASR — LoRA Fine-Tuning

Fine-tuning OpenAI Whisper-small for singing/lyric transcription using LoRA (Parameter-Efficient Fine-Tuning) on the Jamendo Lyrics Dataset.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nsaha26/whisper-singing-asr/blob/main/notebooks/full_pipeline.ipynb)

---

## Problem Statement

Standard ASR systems are designed for speech and perform poorly on singing due to:
- Pitch variations and prolonged phonemes
- Background instrumentation
- Rhythm-based timing mismatches

This project fine-tunes Whisper-small using LoRA to better handle these challenges **without source separation**.

---

## Results

| Model | WER | CER | Latency | VRAM |
|---|---|---|---|---|
| Baseline (zero-shot) | 77.57% | 74.65% | 856.3 ms | 1.96 GB |
| LoRA fine-tuned | 63.00% | 41.54% | 1524.2 ms | 1.96 GB |

- Relative WER reduction: **18.8%** (target was >15%)
- Relative CER reduction: **44.4%**

---

## Project Structure

```
whisper-singing-asr/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── full_pipeline.ipynb     # complete pipeline: data → train → eval → demo
│
├── configs/
│   └── training_config.yaml    # all hyperparameters
│
├── data/
│   └── prepare_dataset.py
│
├── models/
│   └── whisper_lora.py
│
├── training/
│   └── train.py
│
├── evaluation/
│   └── evaluate.py
│
└── demo/
    └── app.py
```

---

## Usage — Two Ways

### Option 1: Run in Colab (Recommended)

No local setup needed. Click the badge above or open `notebooks/full_pipeline.ipynb` directly in Colab.

**What it does, cell by cell:**
1. Installs dependencies
2. Downloads and filters the Jamendo Lyrics dataset
3. Segments songs into 15-second chunks
4. Runs zero-shot baseline evaluation (WER/CER)
5. Fine-tunes Whisper-small with LoRA
6. Evaluates fine-tuned model and compares results
7. Launches an interactive demo — upload any `.mp3` or `.wav` to transcribe

> Requires a GPU runtime in Colab.  
> Runtime → Change runtime type → T4 GPU

---

### Option 2: Run Locally

#### 1. Clone the repo
```bash
git clone https://github.com/nsaha26/whisper-singing-asr.git
cd whisper-singing-asr
```

#### 2. Install dependencies
```bash
pip install -r requirements.txt
```

#### 3. Prepare dataset
```bash
python data/prepare_dataset.py
```

#### 4. Train
```bash
python training/train.py
```

#### 5. Evaluate
```bash
python evaluation/evaluate.py
```

> Local training requires a CUDA-capable GPU.  
> CPU training will work but is extremely slow.

---

## Dataset

**Jamendo Lyrics Dataset** — open-source multilingual singing dataset with word-level timestamps.

Filtering criteria:
- Removed non-lexical content (`non_lexical == False`)
- Removed overlapping lyrics (`lyric_overlap == False`)
- English held out for test set

| Split | Chunks |
|---|---|
| Train | 687 |
| Val | 124 |
| Test (English only) | 53 |

Chunks: 15-second segments with minimum 3 words.

---

## LoRA Configuration

| Parameter | Value |
|---|---|
| Rank (r) | 8 |
| Alpha | 16 |
| Dropout | 0.05 |
| Target modules | q_proj, v_proj, k_proj, out_proj |
| Trainable params | 1,769,472 (0.73% of total) |
| Base model | openai/whisper-small |

---

## Training

| Epoch | Train Loss | Val Loss |
|---|---|---|
| 1 | 10.41 | 2.47 |
| 5 | 3.89 | 1.25 |
| 10 | 1.49 | 0.89 |
| 15 | 1.15 | 0.92 |

- Learning rate: 1e-4 | Warmup: 50 steps
- Batch size: 4 (grad accumulation: 4, effective: 16)
- Best checkpoint: Epoch 7 (val loss: 0.87)

---

## Tech Stack

| Category | Tools |
|---|---|
| ML Framework | PyTorch, Torchaudio |
| Model | HuggingFace Transformers (Whisper) |
| Fine-tuning | PEFT (LoRA) |
| Dataset | HuggingFace Datasets |
| Evaluation | Jiwer (WER/CER) |
| Demo | ipywidgets |

---

## Limitations

- Trained on 15-second chunks — longer songs processed in windows
- No source separation — background music affects accuracy
- Latency increases ~78% vs baseline due to LoRA adapter overhead

---

## Acknowledgements

- [OpenAI Whisper](https://github.com/openai/whisper)
- [Jamendo Lyrics Dataset](https://huggingface.co/datasets/jamendolyrics/jamendolyrics)
- [HuggingFace PEFT](https://github.com/huggingface/peft)