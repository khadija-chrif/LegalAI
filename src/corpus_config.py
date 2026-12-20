"""Description du corpus : un dictionnaire par document."""

CORPUS = [
    {
        "id": "code_travail",
        "name": "Code du travail tunisien (édition 2019)",
        "type": "ocr_json",  # PDF dont la couche texte est corrompue : texte reconstruit par OCR (ocr_pdf.py)
        "path": "data/processed/code_travail_fr.json",
        "first_printed_page": 7,  # avant : titre, loi de promulgation, liste des abrogations
        "domain": "droit du travail",
        "language": "fr",
        "source_url": "A COMPLETER : lien d'où vient code_travail.pdf",
    },
    {
        "id": "loi_92_117",
        "name": "Loi n° 92-117 du 7 décembre 1992 relative à la protection du consommateur",
        "type": "pdf",  # texte directement extractible (PyMuPDF)
        "path": "data/raw/loi_92_117_consommation.pdf",
        "pages": (1, 12),
        "domain": "droit de la consommation",
        "language": "fr",
        "source_url": "https://faolex.fao.org/docs/pdf/Tun190410.pdf",
    },
    {
        "id": "loi_2004_63",
        "name": "Loi organique n° 2004-63 du 27 juillet 2004 portant sur la protection des données à caractère personnel",
        "type": "pdf",
        "path": "data/raw/loi_2004_63_donnees_personnelles.pdf",
        "pages": (1, 14),  # PDF de 19 pages : on garde les 14 premières (total du corpus ~ 40 pages)
        "domain": "protection des données personnelles",
        "language": "fr",
        "source_url": "https://www.ins.tn/sites/default/files/2020-04/Loi%2063-2004%20Fr.pdf",
    },
]