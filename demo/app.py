import torch
import torchaudio
from IPython.display import display, Audio, clear_output
import ipywidgets as widgets
import time
from models.whisper_lora import load_finetuned_model, load_processor

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000
CHUNK_SEC   = 15


def transcribe_audio(audio_path, model, processor):
    try:
        waveform, sr = torchaudio.load(audio_path)
    except Exception as e:
        return f"Audio load error: {e}"

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)

    waveform = waveform.squeeze()[:SAMPLE_RATE * CHUNK_SEC]

    if waveform.shape[0] < SAMPLE_RATE * CHUNK_SEC:
        pad      = torch.zeros(SAMPLE_RATE * CHUNK_SEC - waveform.shape[0])
        waveform = torch.cat([waveform, pad])

    inputs = processor(
        waveform.numpy(),
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    ).input_features.to(DEVICE)

    model.eval()
    with torch.no_grad():
        pred_ids = model.generate(input_features=inputs)

    return processor.batch_decode(pred_ids, skip_special_tokens=True)[0]


def launch_demo():
    print("Loading model...")
    processor = load_processor()
    model     = load_finetuned_model()
    print("Model ready!")

    upload = widgets.FileUpload(accept='.mp3,.wav', multiple=False)
    output = widgets.Output()
    display(upload, output)

    def on_upload(change):
        with output:
            clear_output()

            file_bytes = list(upload.value.values())[0]['content']
            with open("/tmp/demo_audio.wav", "wb") as f:
                f.write(file_bytes)

            print("Playing audio...")
            display(Audio("/tmp/demo_audio.wav", autoplay=True))

            waveform, sr = torchaudio.load("/tmp/demo_audio.wav")
            duration     = min(waveform.shape[-1] / sr, CHUNK_SEC)
            print(f"Transcribing after {duration:.1f}s...")
            time.sleep(duration)

            result = transcribe_audio("/tmp/demo_audio.wav", model, processor)
            print("\nTranscribed Lyrics:\n")
            print(result)

    upload.observe(on_upload, names='value')


if __name__ == "__main__":
    launch_demo()