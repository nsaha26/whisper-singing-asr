import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import get_peft_model, LoraConfig, TaskType, PeftModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_base_model():
    model = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-small"
    ).to(DEVICE)
    return model


def apply_lora(model):
    lora_config = LoraConfig(
        r              = 8,
        lora_alpha     = 16,
        target_modules = ["q_proj", "v_proj", "k_proj", "out_proj"],
        lora_dropout   = 0.05,
        bias           = "none",
        task_type      = TaskType.SEQ_2_SEQ_LM
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def load_finetuned_model(checkpoint_path="./whisper-lora-singing-final"):
    base  = load_base_model()
    model = PeftModel.from_pretrained(base, checkpoint_path).to(DEVICE)

    # Clear bad config keys
    if hasattr(model.config, "suppress_tokens"):
        delattr(model.config, "suppress_tokens")
    if hasattr(model, "base_model"):
        if hasattr(model.base_model.config, "suppress_tokens"):
            delattr(model.base_model.config, "suppress_tokens")

    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens    = None
    return model


def load_processor():
    return WhisperProcessor.from_pretrained("openai/whisper-small")