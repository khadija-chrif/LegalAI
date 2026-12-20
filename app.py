"""LegalAI – interface Streamlit du pipeline RAG.   Lancement : streamlit run app.py"""
import html
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from corpus_config import CORPUS  # noqa: E402
from embeddings import EMBED_MODEL  # noqa: E402
from llm_generator import LLM_MODEL  # noqa: E402
from prompt_builder import detect_lang  # noqa: E402
from rag_pipeline import MIN_SCORE, TOP_K, ask  # noqa: E402

st.set_page_config(page_title="LegalAI", page_icon="⚖️", layout="centered")


def show_text(texte):
    """Affiche un texte ; alignement droite-à-gauche si la langue est l'arabe."""
    if detect_lang(texte) == "ar":
        corps = html.escape(texte).replace("\n", "<br>")
        st.markdown(f'<div dir="rtl" style="text-align:right">{corps}</div>', unsafe_allow_html=True)
    else:
        st.markdown(texte)


def render_result(entry, diagnostic):
    r = entry["result"]
    if r["sufficient"]:
        show_text(r["answer"])
    else:
        st.warning(r["answer"])

    if r["sources"]:
        titre = "Sources citées" if r["sources_are_cited"] else "Passages consultés (aucun article cité explicitement)"
        st.markdown(f"**{titre}**")
        for s in r["sources"]:
            st.markdown(f"- {s['document']} — Article {s['article']}, page {s['page']}")

    if diagnostic:
        with st.expander(f"Diagnostic : {len(r['chunks'])} passages récupérés (statut : {r['reason']})"):
            st.caption(f"Seuil de similarité utilisé : {entry['min_score']:.2f}")
            for c in r["chunks"]:
                m = c["metadata"]
                etat = "retenu" if c["score"] >= entry["min_score"] else "écarté (sous le seuil)"
                st.markdown(f"**[{c['score']:.3f}] Article {m['article_number']}, page {m['page_number']}** · {etat}")
                st.text(c["text"][:700])


# ---------- Barre latérale ----------
with st.sidebar:
    st.header("Paramètres")
    diagnostic = st.toggle("Mode diagnostic", value=False,
                           help="Affiche les passages récupérés, leurs scores et le statut de la réponse.")
    k = st.slider("Passages récupérés (Top-k)", 1, 8, TOP_K)
    min_score = st.slider("Seuil de similarité", 0.30, 0.80, float(MIN_SCORE), 0.01,
                          help="En dessous de ce score, le corpus est jugé insuffisant.")
    if st.button("Effacer l'historique"):
        st.session_state.history = []
    with st.expander("Corpus"):
        for d in CORPUS:
            lien = d["source_url"]
            st.markdown(f"- [{d['name']}]({lien})" if lien.startswith("http") else f"- {d['name']}")
    st.caption(f"Embeddings : {EMBED_MODEL}\n\nLLM : {LLM_MODEL}")

# ---------- Page principale ----------
st.title("⚖️ LegalAI")
st.caption("Assistant d'information sur le droit tunisien (travail, consommation, données personnelles). "
           "Les réponses reposent uniquement sur le corpus.")

if "history" not in st.session_state:
    st.session_state.history = []

for entry in st.session_state.history:
    with st.chat_message("user"):
        show_text(entry["question"])
    with st.chat_message("assistant"):
        render_result(entry, diagnostic)

question = st.chat_input("Posez votre question (français ou arabe)…")
if question:
    with st.chat_message("user"):
        show_text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche dans le corpus et génération de la réponse…"):
                result = ask(question, k=k, min_score=min_score)
        except (SystemExit, Exception) as e:  # Ollama arrêté, modèle absent, index non construit…
            st.error(f"Impossible de répondre : {e}\n\n"
                     "Vérifie qu'Ollama est lancé et que l'index existe (`python src\\build_index.py`).")
        else:
            entry = {"question": question, "result": result, "min_score": min_score}
            render_result(entry, diagnostic)
            st.session_state.history.append(entry)

st.caption("Information générale à vocation pédagogique : ce n'est pas un conseil juridique.")