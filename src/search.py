"""Étape 6 du RAG : retrieval Top-k.   Usage : python src/search.py "question" [k]"""
import sys

import chromadb

from embeddings import embed_query


def retrieve(question, k=4):
    """Retourne les k chunks les plus proches : [{score, text, metadata}, ...]."""
    col = chromadb.PersistentClient(path="vector_db").get_collection("legalai")
    res = col.query(query_embeddings=[embed_query(question)], n_results=k)
    return [
        {"score": 1 - dist, "text": doc, "metadata": meta}  # distance cosinus -> similarité
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


if __name__ == "__main__":
    question = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    for r in retrieve(question, k):
        m = r["metadata"]
        corps = r["text"].split("\n", 1)[-1].replace("\n", " ")
        print(f"[{r['score']:.3f}] Art. {m['article_number']} (p. {m['page_number']}) | {corps[:140]}...")