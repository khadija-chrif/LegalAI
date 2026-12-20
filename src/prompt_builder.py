"""Étape 7 du RAG : Context Augmentation (construction du prompt)."""
import re

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def detect_lang(texte):
    """'ar' si la question contient de l'arabe, sinon 'fr'."""
    return "ar" if ARABIC_RE.search(texte) else "fr"


SYSTEM_PROMPT = """Tu es LegalAI, un assistant d'information sur le droit tunisien.

Règles strictes :
1. Réponds UNIQUEMENT à partir des passages fournis dans le contexte. N'utilise aucune autre connaissance.
2. Si les passages ne contiennent pas l'information précise demandée (une peine, un délai, un montant, une condition...), même s'ils traitent du même sujet, réponds exactement et uniquement : INSUFFISANT
3. Cite les articles utilisés sous la forme « Article X », avec le numéro exact figurant dans le passage. N'invente jamais un numéro d'article ni une loi.
4. Termine toujours ta réponse par une dernière ligne de la forme : Sources : Article X, Article Y (uniquement les articles réellement utilisés).
5. Réponds dans la langue de la question (français ou arabe). Les passages sont en français : tu peux les traduire.
6. Sois précis et concis. Reste au plus près du texte : n'ajoute ni généralisation, ni exemple, ni information qui ne figure pas dans les passages.
7. Tu fournis une information générale, pas un conseil juridique.

Exemple de format (le contenu est fictif) :
Question : Qui peut présenter la demande ?
Réponse : La demande est présentée par l'intéressé ou par son représentant légal (Article 12).
Sources : Article 12"""

INSUFFISANT = "INSUFFISANT"


def format_passages(chunks):
    """Numérote les passages et indique pour chacun le document, l'article et la page."""
    blocs = []
    for i, c in enumerate(chunks, 1):
        m = c["metadata"]
        entete = f"[{i}] {m['document_name']} – Article {m['article_number']} (page {m['page_number']})"
        corps = c["text"].split("\n", 1)[-1]  # on retire la ligne d'en-tête déjà reprise ci-dessus
        blocs.append(f"{entete}\n{corps}")
    return "\n\n".join(blocs)


CONSIGNE_LANGUE = {
    "fr": "Réponds en français.",
    "ar": (
        "Réponds uniquement en arabe, sans mélanger de mots français ou anglais "
        "(la dernière ligne « Sources : Article X » reste en français). "
        "Vocabulaire du texte officiel : travailleur/salarié = العامل ; employeur = المؤجر ; "
        "contrat de travail = عقد الشغل ; article = الفصل."
    ),
}


def build_messages(question, chunks):
    contexte = format_passages(chunks)
    consigne = CONSIGNE_LANGUE[detect_lang(question)]  # langue imposée par le code, pas laissée au modèle
    user = (f"Contexte :\n{contexte}\n\nQuestion : {question}\n\n{consigne}\n"
            "Termine par la ligne « Sources : ... ».")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]