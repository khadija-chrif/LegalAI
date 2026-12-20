"""OCR de pages du Code du travail -> data/processed/<nom>.json"""
import argparse
import json
import re
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSDATA = Path("tessdata").resolve()


def render(page, dpi=300):
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def remove_watermark(img, seuil=110):
    # le texte est noir, le filigrane gris clair : on ne garde que le sombre
    return img.point(lambda v: 0 if v < seuil else 255)


def ocr_page(img, lang):
    config = "--psm 4"
    if (TESSDATA / f"{lang}.traineddata").exists():
        config += f' --tessdata-dir "{TESSDATA}"'
    return pytesseract.image_to_string(img, lang=lang, config=config)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--pages", required=True, help="ex: 272-291 (numéros PDF)")
    ap.add_argument("--lang", default="fra")
    ap.add_argument("--printed-offset", type=int, default=None,
                    help="page imprimée = offset - page PDF (partie française : 292)")
    ap.add_argument("--out", default="data/processed/code_travail_fr.json")
    args = ap.parse_args()

    debut, fin = map(int, args.pages.split("-"))
    doc = pymupdf.open(args.pdf)
    resultats = []

    for n in range(debut, fin + 1):
        texte = ocr_page(remove_watermark(render(doc[n - 1])), args.lang).strip()
        articles = re.findall(r"Article\s+(\d+)", texte)
        imprimee = args.printed_offset - n if args.printed_offset else None
        resultats.append({"pdf_page": n, "printed_page": imprimee,
                          "lang": args.lang, "text": texte})
        print(f"pdf p.{n} (imprimée {imprimee}): {len(texte)} car., articles {articles[:3]}")

    if args.printed_offset:
        resultats.sort(key=lambda r: r["printed_page"])  # ordre de lecture

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {args.out}")