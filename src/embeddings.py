"""Étape 4 du RAG : embeddings calculés par Ollama (modèle multilingue bge-m3).

Aucune dépendance à PyTorch : tout passe par le serveur Ollama local.
Prérequis : `ollama pull bge-m3`
"""
import ollama

EMBED_MODEL = "bge-m3"
BATCH = 16


def _embed(textes):
    vecteurs = []
    try:
        for i in range(0, len(textes), BATCH):
            rep = ollama.embed(model=EMBED_MODEL, input=textes[i:i + BATCH])
            vecteurs.extend(rep["embeddings"])
    except ollama.ResponseError as e:
        raise SystemExit(
            f"Erreur Ollama : {e}\nAs-tu lancé `ollama pull {EMBED_MODEL}` ?"
        )
    except ConnectionError:
        raise SystemExit("Ollama ne répond pas : lance l'application Ollama puis réessaie.")
    return vecteurs


def embed_documents(textes):
    return _embed(textes)


def embed_query(question):
    return _embed([question])[0]