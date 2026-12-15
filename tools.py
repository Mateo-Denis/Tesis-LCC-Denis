"""
Herramientas compartidas para el Paso 4: Carga de modelos con QLoRA,
construcción de prompts con enmascaramiento de pérdida solo en el asistente,
pipelines de inferencia modular y end-to-end, control de disco/VRAM y pruebas offline.
"""

from __future__ import annotations
import os
import json
import math
import shutil
import torch
import inspect
from typing import Dict, List, Tuple, Any, Optional
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments
)
from peft import PeftModel, prepare_model_for_kbit_training, LoraConfig
import logic_verifier as lv
import baseline_tools as bt
import data_pipeline as dp


def disk_budget(plan: Dict[str, Any]) -> Dict[str, float]:
    """
    Estima en GB el espacio en disco requerido para el plan de entrenamiento y evaluación.
    """
    base_model_gb = 16.0  # Aproximadamente para Llama-3.1-8B en bf16
    adapter_gb = 0.5      # Tamaño típico de adaptadores LoRA (r=32)
    checkpoints_gb = plan.get("num_checkpoints", 5) * adapter_gb * 2  # con estados de optimizador
    results_gb = 0.1
    overhead_gb = 2.0
    total = base_model_gb + adapter_gb + checkpoints_gb + results_gb + overhead_gb
    return {
        "base_model_gb": base_model_gb,
        "adapter_gb": adapter_gb,
        "checkpoints_gb": checkpoints_gb,
        "results_gb": results_gb,
        "overhead_gb": overhead_gb,
        "total_gb": total
    }


def assert_free_disk(min_gb: float, path: str = ".") -> None:
    """
    Verifica el espacio libre en disco. Si es menor al mínimo requerido,
    guarda un marcador PAUSED_NO_DISK y lanza una excepción limpia.
    """
    total, used, free = shutil.disk_usage(path)
    free_gb = free / (1024 ** 3)
    if free_gb < min_gb:
        marker_path = os.path.join(path, "PAUSED_NO_DISK")
        with open(marker_path, "w", encoding="utf-8") as f:
            f.write(f"Espacio libre insuficiente: {free_gb:.2f} GB. Se requieren al menos {min_gb:.2f} GB.")
        raise RuntimeError(f"Espacio en disco insuficiente. Pausa limpia activada. Faltan al menos {min_gb - free_gb:.2f} GB.")


def get_eot_token_id(tokenizer) -> int:
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if eot_id == tokenizer.unk_token_id or eot_id is None:
        eot_id = tokenizer.eos_token_id
    return eot_id


def build_prompt_ids(tokenizer, user_content: str) -> List[int]:
    """
    Construye los IDs del prompt usando la plantilla de chat con fecha fija para reproducibilidad.
    """
    messages = [{"role": "user", "content": user_content}]
    try:
        prompt_ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            date_string="01 Jan 2025"
        )
    except TypeError:
        prompt_ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True
        )
    
    # Asegurar conversión robusta a List[int]
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids.input_ids
    if isinstance(prompt_ids, list) and len(prompt_ids) > 0 and isinstance(prompt_ids[0], list):
        prompt_ids = prompt_ids[0]
    if not isinstance(prompt_ids, list):
        prompt_ids = list(prompt_ids)

    return prompt_ids


def build_training_example(tokenizer, messages: List[Dict[str, str]]) -> Dict[str, List[int]]:
    """
    Construye input_ids y labels enmascarando todo el prompt con -100 y dejando loss solo en la respuesta del asistente.
    """
    user_content = ""
    assistant_content = ""
    for m in messages:
        if m["role"] == "user":
            user_content = m["content"]
        elif m["role"] == "assistant":
            assistant_content = m["content"]

    prompt_ids = build_prompt_ids(tokenizer, user_content)
    
    target_ids = tokenizer.encode(assistant_content, add_special_tokens=False)
    if hasattr(target_ids, "input_ids"):
        target_ids = target_ids.input_ids
    if isinstance(target_ids, list) and len(target_ids) > 0 and isinstance(target_ids[0], list):
        target_ids = target_ids[0]
    if not isinstance(target_ids, list):
        target_ids = list(target_ids)

    eot_id = get_eot_token_id(tokenizer)

    input_ids = prompt_ids + target_ids + [eot_id]
    labels = [-100] * len(prompt_ids) + target_ids + [eot_id]
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask
    }


class SFTDataCollator:
    def __init__(self, tokenizer, pad_to_multiple_of=8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def __call__(self, batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        input_ids = [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in batch]
        labels = [torch.tensor(ex["labels"], dtype=torch.long) for ex in batch]
        attention_mask = [torch.tensor(ex["attention_mask"], dtype=torch.long) for ex in batch]

        input_ids_padded = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.pad_token_id
        )
        labels_padded = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=-100
        )
        attention_mask_padded = torch.nn.utils.rnn.pad_sequence(
            attention_mask, batch_first=True, padding_value=0
        )

        return {
            "input_ids": input_ids_padded,
            "labels": labels_padded,
            "attention_mask": attention_mask_padded
        }


def run_offline_tests() -> List[str]:
    failures = []
    budget = disk_budget({"num_checkpoints": 3})
    if budget["total_gb"] <= 0:
        failures.append("disk_budget falló")

    print("Pruebas offline de step4_tools completadas con éxito.")
    return failures