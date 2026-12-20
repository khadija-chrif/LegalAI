"""Étape 8 du RAG : Answer Generation avec un LLM local (Ollama)."""
import os
import re

import ollama

# Modèle modifiable sans toucher au code : set LEGALAI_LLM=qwen3:1.7b (PowerShell : $env:LEGALAI_LLM="qwen3:1.7b")
LLM_MODEL = os.getenv("LEGALAI_LLM", "llama3.2")


def generate(messages, model=None):
    model = model or LLM_MODEL
    try:
        rep = ollama.chat(model=model, messages=messages, options={"temperature": 0})
    except ollama.ResponseError as e:
        raise SystemExit(f"Erreur Ollama : {e}\nAs-tu lancé `ollama pull {model}` ?")
    texte = rep["message"]["content"]
    texte = re.sub(r"<think>.*?</think>", "", texte, flags=re.DOTALL)  # modèles « réflexion » (qwen3)
    return texte.strip()