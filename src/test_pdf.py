import re
import sys
import pymupdf

path = sys.argv[1]
doc = pymupdf.open(path)

FR = re.compile(r"\b(le|la|les|de|des|du|et|article|travail|employeur|salarié|contrat)\b", re.I)
AR = re.compile(r"[\u0600-\u06FF]")

def classify(text):
    if len(text.strip()) < 50:
        return "vide"
    if len(FR.findall(text)) >= 15:
        return "français"
    if len(AR.findall(text)) >= 100:
        return "arabe"
    return "illisible"

kinds = [classify(page.get_text()) for page in doc]

print(f"Pages : {len(doc)}")
start = 0
for i in range(1, len(kinds) + 1):
    if i == len(kinds) or kinds[i] != kinds[start]:
        print(f"pages {start + 1:>3} à {i:>3} : {kinds[start]}")
        start = i

if len(sys.argv) > 2:
    n = int(sys.argv[2])
    print(f"\n--- Texte de la page {n} ---")
    print(doc[n - 1].get_text()[:1500])