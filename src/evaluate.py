"""Évaluation du pipeline RAG sur data/eval/questions.csv.

Usage :
  python src/evaluate.py                    # retrieval seul (rapide, sans LLM)
  python src/evaluate.py --full             # + génération par le LLM et sources citées
  python src/evaluate.py --threshold 0.50   # autre seuil de similarité
  python src/evaluate.py --k 6              # autre Top-k

Sorties : data/eval/results.csv (Excel) et data/eval/results.md (à coller dans la fiche).
"""
import argparse
import csv
import io
import sys
from pathlib import Path

from corpus_config import CORPUS
from llm_generator import LLM_MODEL
from rag_pipeline import MIN_SCORE, TOP_K, ask
from search import retrieve

QUESTIONS = Path("data/eval/questions.csv")
OUT_CSV = Path("data/eval/results.csv")
OUT_MD = Path("data/eval/results.md")
NOM_VERS_ID = {d["name"]: d["id"] for d in CORPUS}


def article_match(article, attendus):
    """'6' = exactement l'article 6 ; '21*' = l'article 21 et ses sous-articles (21-2, 21-13...)."""
    for e in attendus:
        if e.endswith("*"):
            base = e[:-1]
            if article == base or article.startswith(base + "-"):
                return True
        elif article == e:
            return True
    return False


def chunk_correct(meta, doc_id, attendus):
    return meta["document_id"] == doc_id and article_match(meta["article_number"], attendus)


COLONNES = ["id", "question", "lang", "type", "expected_doc", "expected_articles"]


def lire_questions(path):
    """Lit le CSV des questions ; accepte les virgules et les points-virgules (Excel en français)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        contenu = f.read()
    entete = contenu.splitlines()[0] if contenu.strip() else ""
    sep = ";" if entete.count(";") > entete.count(",") else ","
    lecteur = csv.DictReader(io.StringIO(contenu), delimiter=sep)
    lignes = list(lecteur)
    manquantes = [c for c in COLONNES if c not in (lecteur.fieldnames or [])]
    if manquantes:
        raise SystemExit(f"{path} : colonnes manquantes {manquantes}.\n"
                         f"En-tête lu : {lecteur.fieldnames}\nColonnes attendues : {COLONNES}")
    lignes = [l for l in lignes if (l.get("id") or "").strip()]  # ignore les lignes vides
    for l in lignes:
        for c in COLONNES:
            l[c] = (l.get(c) or "").strip()
        l["attendus"] = [a.strip() for a in l["expected_articles"].split(";") if a.strip()]
    return lignes


def evaluer(q, k, seuil, full):
    if full:
        r = ask(q["question"], k=k, min_score=seuil)
        chunks = r["chunks"]
    else:
        r, chunks = None, retrieve(q["question"], k)

    top1 = chunks[0]["score"] if chunks else 0.0
    row = {
        "id": q["id"], "question": q["question"], "lang": q["lang"], "type": q["type"],
        "expected_doc": q["expected_doc"], "expected_articles": q["expected_articles"],
        "top_k": " | ".join(f"Art.{c['metadata']['article_number']} [{c['score']:.3f}]" for c in chunks),
        "top1_score": round(top1, 3),
    }

    en_corpus = q["type"] == "in_corpus"
    rang = next((i for i, c in enumerate(chunks, 1) if chunk_correct(c["metadata"], q["expected_doc"], q["attendus"])), None) \
        if en_corpus else None
    row["rank_first_hit"] = rang or ""
    row["hit_at_1"] = int(rang == 1) if en_corpus else ""
    row["hit_at_k"] = int(rang is not None) if en_corpus else ""
    row["rr"] = round(1 / rang, 3) if rang else (0 if en_corpus else "")

    if full:
        accepte = r["sufficient"]
        row["llm"] = LLM_MODEL
        row["statut"] = r["reason"]
        cites = r["sources"] if r["sources_are_cited"] else []
        row["sources_citees"] = "; ".join(f"Art.{s['article']} ({NOM_VERS_ID.get(s['document'], '?')})" for s in cites)
        row["cite_attendu"] = int(any(
            NOM_VERS_ID.get(s["document"]) == q["expected_doc"] and article_match(s["article"], q["attendus"])
            for s in cites)) if en_corpus else ""
        row["reponse"] = r["answer"].replace("\n", " ")[:300]
    else:
        accepte = top1 >= seuil
    row["decision"] = "répondu" if accepte else "refusé"
    row["decision_correcte"] = int(accepte == en_corpus)
    row["qualite_reponse (a remplir : correcte / partielle / fausse)"] = ""
    return row


def moyenne(vals):
    vals = [v for v in vals if v != ""]
    return sum(vals) / len(vals) if vals else float("nan")


def resume(rows, seuil, k, full):
    dans = [r for r in rows if r["type"] == "in_corpus"]
    hors = [r for r in rows if r["type"] != "in_corpus"]
    print(f"\n=== RÉSULTATS (Top-k = {k}, seuil = {seuil:.2f}) ===")
    print(f"\nRETRIEVAL sur {len(dans)} questions du corpus")
    print(f"  Hit@1 : {sum(r['hit_at_1'] for r in dans)}/{len(dans)}  ({100 * moyenne([r['hit_at_1'] for r in dans]):.0f} %)")
    print(f"  Hit@{k} : {sum(r['hit_at_k'] for r in dans)}/{len(dans)}  ({100 * moyenne([r['hit_at_k'] for r in dans]):.0f} %)")
    print(f"  MRR   : {moyenne([r['rr'] for r in dans]):.3f}")
    for langue in ("fr", "ar"):
        sous = [r for r in dans if r["lang"] == langue]
        if sous:
            print(f"    en {langue} : Hit@{k} = {sum(r['hit_at_k'] for r in sous)}/{len(sous)}")
    if full:
        print(f"  Article attendu cité dans la réponse : {sum(r['cite_attendu'] for r in dans)}/{len(dans)}")

    acceptes = [r for r in dans if r["decision"] == "répondu"]
    refuses = [r for r in hors if r["decision"] == "refusé"]
    print(f"\nDÉCISION « répondre / refuser »")
    print(f"  Questions du corpus auxquelles on répond : {len(acceptes)}/{len(dans)}")
    print(f"  Questions hors corpus correctement refusées : {len(refuses)}/{len(hors)}")
    for r in dans:
        if r["decision"] == "refusé":
            print(f"    ! faux refus : {r['id']} (score {r['top1_score']})")
    for r in hors:
        if r["decision"] == "répondu":
            print(f"    ! fausse acceptation : {r['id']} (score {r['top1_score']})")

    print("\nCALIBRATION DU SEUIL (d'après le score du meilleur passage)")
    print("  seuil | corpus acceptées | hors corpus refusées")
    for t in [x / 100 for x in range(40, 76, 2)]:
        a = sum(r["top1_score"] >= t for r in dans)
        b = sum(r["top1_score"] < t for r in hors)
        marque = "  <- seuil utilisé" if abs(t - seuil) < 0.005 else ""
        print(f"  {t:.2f}  |  {a:>2}/{len(dans):<2}           |  {b:>2}/{len(hors):<2}{marque}")


def ecrire(rows, full, suffixe=""):
    out_csv = OUT_CSV.with_name(f"results{suffixe}.csv")
    out_md = OUT_MD.with_name(f"results{suffixe}.md")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    colonnes = list(rows[0].keys())
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colonnes)
        w.writeheader()
        w.writerows(rows)

    md = ["| # | Question | Attendu | Meilleur passage (score) | Rang | Décision |", "|---|---|---|---|---|---|"]
    for r in rows:
        attendu = f"{r['expected_doc']} Art. {r['expected_articles'].replace(';', ', ')}" if r["type"] == "in_corpus" else "— (hors corpus)"
        meilleur = r["top_k"].split(" | ")[0] if r["top_k"] else "—"
        md.append(f"| {r['id']} | {r['question']} | {attendu} | {meilleur} | {r['rank_first_hit'] or '—'} | {r['decision']} |")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nFichiers écrits : {out_csv}  et  {out_md}")


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(QUESTIONS))
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--threshold", type=float, default=MIN_SCORE)
    ap.add_argument("--full", action="store_true", help="appelle aussi le LLM (plus lent)")
    ap.add_argument("--tag", default="", help="suffixe des fichiers de résultats (ex. --tag qwen3_4b)")
    args = ap.parse_args(argv)

    questions = lire_questions(args.questions)
    print(f"{len(questions)} questions ({'avec génération LLM : ' + LLM_MODEL if args.full else 'sans génération LLM'})")
    rows = []
    for i, q in enumerate(questions, 1):
        rows.append(evaluer(q, args.k, args.threshold, args.full))
        print(f"  [{i}/{len(questions)}] {q['id']} : {rows[-1]['decision']} (score {rows[-1]['top1_score']})")
    resume(rows, args.threshold, args.k, args.full)
    ecrire(rows, args.full, f"_{args.tag}" if args.tag else "")


if __name__ == "__main__":
    main()