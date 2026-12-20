"""Affiche, à partir de data/eval/results.csv, les cas à examiner à la main."""
import csv
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

chemin = sys.argv[1] if len(sys.argv) > 1 else "data/eval/results.csv"
with open(chemin, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
dans = [r for r in rows if r["type"] == "in_corpus"]
hors = [r for r in rows if r["type"] != "in_corpus"]

print("1) Questions du corpus où le bon passage n'est pas classé 1er :")
for r in dans:
    if r["hit_at_1"] != "1":
        print(f"  {r['id']} rang={r['rank_first_hit'] or 'absent'} | attendu : {r['expected_doc']} Art.{r['expected_articles']}")
        print(f"     retrouvés : {r['top_k']}")

print("\n2) Questions du corpus où l'article attendu n'est pas cité dans la réponse :")
if "cite_attendu" not in rows[0]:
    print("  (lance d'abord : python src\\evaluate.py --full)")
else:
    for r in dans:
        if r["cite_attendu"] != "1":
            print(f"  {r['id']} | attendu : Art.{r['expected_articles']} | cité : {r['sources_citees'] or 'aucun article'}")
            print(f"     réponse : {r['reponse'][:230]}")

print("\n3) Questions hors corpus :")
for r in hors:
    print(f"  {r['id']} -> {r['decision']} (score {r['top1_score']}) | {r['question'][:70]}")
    if r["decision"] == "répondu" and r.get("reponse"):
        print(f"     réponse : {r['reponse'][:350]}")