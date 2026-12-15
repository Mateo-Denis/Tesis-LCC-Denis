"""
Script de inferencia modular para evaluar el adaptador LoRA entrenado (M_modular).
"""

import os
# Forzar modo offline estricto para garantizar lectura local de la caché
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

def load_base_model(model_id: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"):
    print("Cargando tokenizador...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    print("Cargando modelo base cuantizado en 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True
    )

    base_model.eval()
    print("¡Modelo base listo para inferencia!")
    return base_model, tokenizer


def load_trained_model(adapter_path: str = "models/runs/M_modular"):
    model_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    base_model, tokenizer = load_base_model(model_id)

    print(f"Acoplando el adaptador LoRA desde: {adapter_path}...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    
    print("¡Modelo listo para inferencia!")
    return model, tokenizer


def generate_response(
    model,
    tokenizer,
    prompt_text: str,
    max_new_tokens: int = 512,
    do_sample: bool = True,
) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    
    # Aplicar estrictamente la misma plantilla de chat que en el entrenamiento
    try:
        prompt_str = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            date_string="01 Jan 2025"
        )
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False
        )
        
    inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
    
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = 0.1

    with torch.no_grad():
        outputs = model.generate(**inputs, **generation_kwargs)
        
    # Recortar los tokens de entrada para devolver únicamente la respuesta generada
    input_len = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_len:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return response


if __name__ == "__main__":
    # Cargar el modelo con el adaptador M_modular
    model, tokenizer = load_trained_model("models/runs/M_modular")
    
    # Ejemplo de prueba enfocado en lógica proposicional
    test_prompt = "Formaliza la siguiente oración y determina su validez lógica: 'Si llueve y hace frío, entonces nos quedamos en casa. Llueve y hace frío. Por lo tanto, nos quedamos en casa.'"
    
    print(f"\n[Prompt de Prueba]:\n{test_prompt}\n")
    
    response = generate_response(model, tokenizer, test_prompt)
    print(f"[Respuesta del Modelo Fin-Tuned]:\n{response}")