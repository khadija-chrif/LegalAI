"""Pipeline RAG complet : retrieval -> garde-fou -> prompt -> génération -> sources.

Usage : python src/rag_pipeline.py "question" [--debug]
"""
import re
import sys

from llm_generator import LLM_MODEL, generate
from prompt_builder import INSUFFISANT, build_messages, detect_lang
from search import retrieve

TOP_K = 4
# Seuil de similarité cosinus (bge-m3). Mesuré sur 20 questions : hors corpus évident <= 0.47,
# questions du corpus >= 0.58 ; toute valeur entre 0.48 et 0.58 donne le même résultat.
MIN_SCORE = 0.52

MSG_FR = "Les documents du corpus ne contiennent pas assez d'informations pour répondre à cette question."
MSG_AR = "لا تتوفر في الوثائق المتاحة معلومات كافية للإجابة عن هذا السؤال."

# Numéros d'articles cités : "Article 6", "articles 14, 15 et 42", "Art. 21-13", "Article 5 bis", "الفصل 6", "الفصل ٦"
NUM = r"(?:premier|[\d٠-٩]+(?:-[\d٠-٩]+)?(?:\s+(?:bis|ter|quater))?)"
CITATION_RE = re.compile(
    r"(?:\b(?:articles?|art)\.?|الفصل|الفصول)\s*(" + NUM + r"(?:\s*(?:,|;|et|ou|و)\s*" + NUM + r")*)",
    re.IGNORECASE,
)
NUM_RE = re.compile(NUM, re.IGNORECASE)
CHIFFRES_AR = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
SOURCES_LINE_RE = re.compile(r"^\W*(sources?|المصادر|المصدر)\s*:", re.IGNORECASE)


def message_insuffisant(question):
    return MSG_AR if detect_lang(question) == "ar" else MSG_FR


def articles_cites(texte):
    """Numéros d'articles mentionnés dans le texte, au même format que les métadonnées."""
    nums = set()
    for groupe in CITATION_RE.findall(texte):
        for brut in NUM_RE.findall(groupe):
            n = re.sub(r"\s*-\s*", "-", brut.translate(CHIFFRES_AR).strip().lower())
            nums.add("1" if n == "premier" else n)
    return nums


def separer_sources(reponse):
    """Sépare le corps de la réponse de sa dernière ligne « Sources : ... » (affichée à part par l'interface)."""
    lignes = reponse.strip().splitlines()
    if lignes and SOURCES_LINE_RE.match(lignes[-1].strip()):
        corps = "\n".join(lignes[:-1]).strip()
        return (corps or reponse.strip()), lignes[-1].strip()
    return reponse.strip(), ""


def est_insuffisant(reponse):
    a = reponse.strip()
    return bool(re.match(r"^\W*" + INSUFFISANT + r"\b", a, re.IGNORECASE)) or \
        (len(a) < 60 and INSUFFISANT in a.upper())


def ask(question, k=TOP_K, min_score=MIN_SCORE):
    chunks = retrieve(question, k)  # tous les candidats (utile pour le mode diagnostic)
    retenus = [c for c in chunks if c["score"] >= min_score]

    # Garde-fou n°1 : le retrieval ne trouve rien d'assez proche -> on n'appelle même pas le LLM
    if not retenus:
        return {"answer": message_insuffisant(question), "sufficient": False,
                "reason": "score_trop_bas", "sources": [], "sources_are_cited": False,
                "consulted": [], "chunks": chunks}

    brute = generate(build_messages(question, retenus))

    # Garde-fou n°2 : le LLM juge lui-même que les passages ne suffisent pas
    if est_insuffisant(brute):
        return {"answer": message_insuffisant(question), "sufficient": False,
                "reason": "juge_par_le_llm", "sources": [], "sources_are_cited": False,
                "consulted": [], "chunks": chunks}

    answer, _ligne_sources = separer_sources(brute)

    def ref(c):
        m = c["metadata"]
        return {"document": m["document_name"], "article": m["article_number"], "page": m["page_number"]}

    def sans_doublon(chunks_):
        refs = []
        for c in chunks_:
            if ref(c) not in refs:
                refs.append(ref(c))
        return refs

    # Un même numéro d'article peut exister dans plusieurs documents (ex. « Article 6 ») :
    # pour chaque numéro cité, on garde le document dont le passage est le mieux classé.
    cites = articles_cites(brute)  # corps + ligne « Sources : »
    garde = set()
    for n in cites:
        candidats = [c for c in retenus if c["metadata"]["article_number"] == n]
        if candidats:
            doc_id = candidats[0]["metadata"]["document_id"]  # `retenus` est trié par score décroissant
            garde.update(id(c) for c in candidats if c["metadata"]["document_id"] == doc_id)
    cites_chunks = [c for c in retenus if id(c) in garde]

    # Sources = articles réellement cités dans la réponse ; à défaut, tous les passages fournis au LLM
    sources = sans_doublon(cites_chunks) if cites_chunks else sans_doublon(retenus)
    return {"answer": answer, "sufficient": True, "reason": "ok",
            "sources": sources, "sources_are_cited": bool(cites_chunks),
            "consulted": sans_doublon(retenus), "chunks": chunks}


if __name__ == "__main__":
    question = sys.argv[1]
    debug = "--debug" in sys.argv
    r = ask(question)
    print(f"\nRéponse ({LLM_MODEL}) :\n{r['answer']}\n")
    if r["sources"]:
        print("Sources citées :" if r.get("sources_are_cited") else "Passages consultés (aucun article cité) :")
        for s in r["sources"]:
            print(f"  - {s['document']}, Article {s['article']}, page {s['page']}")
    if debug:
        print(f"\n[diagnostic] statut = {r['reason']}")
        for c in r["chunks"]:
            m = c["metadata"]
            print(f"  [{c['score']:.3f}] Art. {m['article_number']} p.{m['page_number']}")
