"""Étapes 4-5 du RAG : embeddings + indexation dans ChromaDB.

Entrée : data/processed/chunks.json   Sortie : vector_db/ (base persistante)
"""
import json
from pathlib import Path

import chromadb

from embeddings import EMBED_MODEL, embed_documents

CHUNKS_PATH = Path("data/processed/chunks.json")
DB_DIR = "vector_db"
COLLECTION = "legalai"


def main():
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    print(f"{len(chunks)} chunks chargés")

    print(f"Calcul des embeddings avec {EMBED_MODEL} (Ollama)...")
    vecteurs = embed_documents([c["text"] for c in chunks])
    print(f"{len(vecteurs)} vecteurs de dimension {len(vecteurs[0])}")

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)  # on repart d'une base propre
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vecteurs,
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"{col.count()} chunks indexés dans {DB_DIR}/")


if __name__ == "__main__":
    main()