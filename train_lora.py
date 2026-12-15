"""
Script de entrenamiento por línea de comandos para Llama 3.1 8B con QLoRA.
Soporta reanudación, guardias de VRAM y disco, y registro detallado en JSONL.
"""

from __future__ import annotations
import os
import sys
import json
import argparse
import logging
from datetime import datetime
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
import tools as st4
import data_pipeline as dp

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def check_gpu_memory():
    if not torch.cuda.is_available():
        print("Error: No se detectó ninguna GPU CUDA disponible.")
        sys.exit(1)
    free_mem_bytes, total_mem_bytes = torch.cuda.mem_get_info()
    free_gb = free_mem_bytes / (1024 ** 3)
    logger.info(f"VRAM disponible: {free_gb:.2f} GB (Total: {total_mem_bytes / (1024 ** 3):.2f} GB)")
    if free_gb < 14.0:
        print(f"Error crítico: VRAM insuficiente ({free_gb:.2f} GB libres). Se requieren al menos 14 GB libres.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento QLoRA para Llama 3.1 8B")
    parser.add_argument("--config", type=str, required=True, help="Ruta al archivo JSON de configuración")
    parser.add_argument("--run_name", type=str, required=True, help="Nombre de la ejecución (ej: M_modular o E_end2end)")
    parser.add_argument("--resume", action="store_true", help="Reanudar desde el último checkpoint")
    args = parser.parse_args()

    # 1. Comprobación de recursos GPU
    check_gpu_memory()

    # 2. Cargar configuración
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    run_dir = os.path.join("models", "runs", args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Comprobación de disco inicial
    plan = {"num_checkpoints": config.get("save_total_limit", 3)}
    budget = st4.disk_budget(plan)
    st4.assert_free_disk(budget["total_gb"])

    # 3. Cargar Tokenizer
    model_id = config.get("model_id", "meta-llama/Llama-3.1-8B-Instruct")
    logger.info(f"Cargando tokenizer para {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4. Cargar Datos SFT
    train_file = config.get("train_file")
    val_file = config.get("val_file")
    logger.info(f"Cargando datos de entrenamiento desde {train_file}...")

    train_examples = []
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            ex = st4.build_training_example(tokenizer, item["messages"])
            if len(ex["input_ids"]) <= config.get("max_seq_tokens", 2048):
                train_examples.append(ex)

    val_examples = []
    if val_file and os.path.exists(val_file):
        with open(val_file, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                ex = st4.build_training_example(tokenizer, item["messages"])
                if len(ex["input_ids"]) <= config.get("max_seq_tokens", 2048):
                    val_examples.append(ex)

    logger.info(f"Ejemplos cargados - Train: {len(train_examples)}, Val: {len(val_examples)}")

    # 5. Configurar Modelo Cuantizado (4-bit BNB)
    logger.info("Configurando cuantización de 4 bits...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        local_files_only=True
    )

    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=config.get("lora_r", 32),
        lora_alpha=config.get("lora_alpha", 64),
        lora_dropout=config.get("lora_dropout", 0.05),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 6. Argumentos de Entrenamiento
    training_args = TrainingArguments(
        output_dir=run_dir,
        per_device_train_batch_size=config.get("batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 16),
        learning_rate=config.get("learning_rate", 1e-4),
        logging_steps=10,
        eval_strategy="steps" if val_examples else "no",
        eval_steps=config.get("eval_steps", 50),
        save_strategy="steps",
        save_steps=config.get("save_steps", 50),
        save_total_limit=config.get("save_total_limit", 3),
        fp16=False,
        bf16=True,
        num_train_epochs=config.get("num_epochs", 2),
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none"
    )

    collator = st4.SFTDataCollator(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_examples,
        eval_dataset=val_examples if val_examples else None,
        data_collator=collator
    )

    # 7. Ejecutar entrenamiento con manejo de disco seguro
    logger.info("Iniciando entrenamiento QLoRA...")
    try:
        trainer.train(resume_from_checkpoint=args.resume)
        trainer.save_model(run_dir)
        tokenizer.save_pretrained(run_dir)
        logger.info(f"Entrenamiento finalizado con éxito. Modelo guardado en {run_dir}")
    except Exception as e:
        logger.error(f"Error durante el entrenamiento: {e}")
        raise e


if __name__ == "__main__":
    main()