"""Preprocessing + chunking par article pour tout le corpus décrit dans corpus_config.py.

Sortie : data/processed/chunks.json
"""
import json
import re
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from corpus_config import CORPUS

OUT_PATH = Path("data/processed/chunks.json")

# Début d'un article, au début d'une ligne, dans les formats rencontrés :
#   "Article 6 (Modifié par ...).-"   "Article 21. (Modifié ...)"   "Article 21-13 (Ajouté ...)"
#   "Article premier -"   "Art.2-"   "Art10-"   "Art 22-"   "Art. 7 :"   "Article premier :"
# On exige ce qui suit le numéro (parenthèse, tiret ou deux-points) pour ne pas confondre
# un titre d'article avec un renvoi ("Article 14 du présent code...").
# Cas particuliers de la loi 2004-63 : "Art. 32 Au sens de la présente loi..." (aucune ponctuation après
# le numéro). Selon l'extraction du PDF, le numéro peut être suivi d'un mot à majuscule, collé ou non,
# ou rester seul en fin de ligne. On l'accepte ; un renvoi comme "Article 14 du présent code" (mot en
# minuscule après le numéro) n'est pas pris pour un titre.
ARTICLE_RE = re.compile(
    r"^(?-i:Article|ARTICLE|Art|ART)\s*\.?\s*(premier|\d+(?:-\d+)?(?:\s+(?:bis|ter|quater|quinquies))?)"
    r"(?=\s*\.?\s*(?:\(|[-–—:])|\s*$|\s*(?-i:[A-ZÀÂÉÈÊÎÔÙÛÇ]))",
    re.IGNORECASE,
)
SECTION_RE = re.compile(r"^(LIVRE|TITRE|CHAPITRE|SECTION|SOUS-SECTION)\b", re.IGNORECASE)
PAGE_NUMBER_RE = re.compile(r"^\d{1,3}$")
OCR_FIX_RE = re.compile(r"^(Article\s+\d+(?:-\d+)?)\s*[Ss](?=\s*\.\s*-)")  # "Article 5S.-" -> "Article 5.-"


def normalise_numero(brut):
    brut = brut.strip().lower()
    return "1" if brut == "premier" else brut


def charger_pages(doc):
    """Retourne [{pdf_page, printed_page, text}, ...] dans l'ordre de lecture."""
    if doc["type"] == "ocr_json":
        pages = json.loads(Path(doc["path"]).read_text(encoding="utf-8"))
        pages = [p for p in pages if p["printed_page"] >= doc.get("first_printed_page", 1)]
        return sorted(pages, key=lambda p: p["printed_page"])
    if doc["type"] == "pdf":
        pdf = pymupdf.open(doc["path"])
        debut, fin = doc.get("pages", (1, len(pdf)))
        return [{"pdf_page": n, "printed_page": n, "text": pdf[n - 1].get_text()}
                for n in range(debut, min(fin, len(pdf)) + 1)]
    raise ValueError(f"type de document inconnu : {doc['type']}")


def lignes_utiles(texte):
    for ligne in texte.splitlines():
        s = ligne.strip()
        if PAGE_NUMBER_RE.match(s):  # numéro de page seul
            continue
        yield OCR_FIX_RE.sub(r"\1", s)


def extraire_articles(pages):
    articles, courant, section = [], None, ""
    for page in pages:
        lignes = list(lignes_utiles(page["text"]))
        i = 0
        while i < len(lignes):
            ligne = lignes[i]
            m = ARTICLE_RE.match(ligne)
            if m:
                if courant:
                    articles.append(courant)
                courant = {"article": normalise_numero(m.group(1)), "section": section,
                           "pdf_page": page["pdf_page"], "printed_page": page["printed_page"],
                           "lignes": [ligne]}
            elif SECTION_RE.match(ligne) or (ligne.isupper() and len(ligne) > 8):
                suite = ""
                if (SECTION_RE.match(ligne) and i + 1 < len(lignes) and lignes[i + 1]
                        and not ARTICLE_RE.match(lignes[i + 1]) and len(lignes[i + 1]) < 80):
                    suite = " – " + lignes[i + 1]
                    i += 1
                section = (ligne + suite).strip()
            elif courant is not None:
                courant["lignes"].append(ligne)  # "" = saut de paragraphe
            i += 1
    if courant:
        articles.append(courant)
    return articles


def texte_propre(lignes):
    paragraphes, buf = [], []
    for l in lignes:
        if l == "":
            if buf:
                paragraphes.append(" ".join(buf))
                buf = []
        else:
            buf.append(l)
    if buf:
        paragraphes.append(" ".join(buf))
    return "\n".join(paragraphes)


def construire_chunks(articles, doc, taille=1000, chevauchement=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=taille, chunk_overlap=chevauchement, separators=["\n", ". ", " ", ""])
    chunks, vus = [], {}
    for a in articles:
        corps = texte_propre(a["lignes"])
        morceaux = splitter.split_text(corps) if len(corps) > taille else [corps]
        for k, morceau in enumerate(morceaux, 1):
            suffixe = f" (partie {k}/{len(morceaux)})" if len(morceaux) > 1 else ""
            base = f"{doc['id']}_art{a['article']}_{k}".replace(" ", "")
            vus[base] = vus.get(base, 0) + 1  # garde-fou : un titre répété ne doit pas créer un id en double
            cid = base if vus[base] == 1 else f"{base}_dup{vus[base]}"
            chunks.append({
                "id": cid,
                "text": f"{doc['name']} – Article {a['article']}{suffixe}\n{morceau}",
                "metadata": {
                    "document_id": doc["id"], "document_name": doc["name"],
                    "domain": doc["domain"], "language": doc["language"],
                    "article_number": a["article"], "section": a["section"],
                    "page_number": a["printed_page"], "pdf_page": a["pdf_page"],
                    "source_url": doc["source_url"],
                },
            })
    return chunks


def articles_manquants(articles):
    """Numéros entiers absents de la séquence (signale un titre mal lu)."""
    entiers = sorted({int(a["article"]) for a in articles if a["article"].isdigit()})
    return [n for n in range(entiers[0], entiers[-1] + 1) if n not in entiers] if entiers else []


PREPROCESS_VERSION = "v3 (titres sans ponctuation / en fin de ligne)"


def main(corpus=CORPUS, out=OUT_PATH):
    print(f"preprocess.py {PREPROCESS_VERSION}")
    tous, total_pages = [], 0
    for doc in corpus:
        print(f"\n== {doc['name']}")
        if not Path(doc["path"]).exists():
            print(f"   [!] fichier introuvable : {doc['path']} (document ignoré)")
            continue
        pages = charger_pages(doc)
        articles = extraire_articles(pages)
        chunks = construire_chunks(articles, doc)
        total_pages += len(pages)
        tous.extend(chunks)
        print(f"   {len(pages)} pages -> {len(articles)} articles -> {len(chunks)} chunks")
        print("   articles :", ", ".join(a["article"] for a in articles))
        manquants = articles_manquants(articles)
        if manquants:
            print(f"   [!] ATTENTION : articles absents de la séquence : {manquants} (titre mal lu ou page non incluse ?)")
        else:
            print("   séquence des articles continue : OK")
        if "A COMPLETER" in doc["source_url"]:
            print("   [!] source_url à compléter dans src/corpus_config.py")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tous, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nTOTAL : {len(tous)} chunks, {total_pages} pages (cahier des charges : environ 15 à 40) -> {out}")


if __name__ == "__main__":
    main()