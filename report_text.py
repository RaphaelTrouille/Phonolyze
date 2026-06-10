import collections
import math
import os
from pathlib import Path
from phonemizer import phonemize


def calculer_entropie(texte):
    """Calcule l'entropie de Shannon au niveau des caractères."""
    if not texte:
        return 0.0
    # Compte les occurrences de chaque caractère
    counts = collections.Counter(texte)
    total = sum(counts.values())
    # Applique la formule de Shannon : -H = sum(p_i * log2(p_i))
    entropie = -sum(
        (count / total) * math.log2(count / total) for count in counts.values()
    )
    return entropie


def extraire_phonemes_et_diphones(texte):
    """Phonemise le texte et extrait les phonèmes uniques et les diphones."""
    # Phonemisation pour le français (fr-fr)
    # strip=True retire les espaces superflus en début/fin de phonémisation
    phonemes_str = phonemize(
        texte,
        language="fr-fr",
        backend="espeak",
        strip=True,
        preserve_punctuation=False,
    )

    # Nettoyage simple pour ne garder que les symboles phonétiques (on ignore les espaces)
    liste_phonemes = [char for char in phonemes_str if not char.isspace()]

    # Calcul des diphones (couples de phonèmes consécutifs)
    liste_diphones = []
    for i in range(len(liste_phonemes) - 1):
        diphone = f"{liste_phonemes[i]}_{liste_phonemes[i+1]}"
        liste_diphones.append(diphone)

    phonemes_uniques = set(liste_phonemes)
    diphones_uniques = set(liste_diphones)

    return phonemes_uniques, diphones_uniques


def analyser_fichier(chemin_fichier):
    """Analyse un fichier texte spécifique."""
    with open(chemin_fichier, "誠", encoding="utf-8") as f:
        texte = f.read()

    # 1. Nombre de mots
    nb_mots = len(texte.split())

    # 2. Entropie de Shannon
    entropie = calculer_entropie(texte)

    # 3. Phonèmes et Diphones
    phonemes, diphones = extraire_phonemes_et_diphones(texte)

    return {
        "nb_mots": nb_mots,
        "entropie": entropie,
        "phonemes_couvertures": len(phonemes),
        "liste_phonemes": sorted(list(phonemes)),
        "diphones_couvertures": len(diphones),
    }


def main():
    # Définition du chemin du dossier data
    dossier_data = Path("data/raw_texts")
    fichier_sortie = "rapport_analyse.txt"

    categories = ["culture", "nature", "personality", "sport"]

    # Vérification de l'existence du dossier data
    if not dossier_data.exists():
        print(
            "Le dossier 'data' n'existe pas. Assurez-vous d'être dans le bon répertoire."
        )
        return

    with open(fichier_sortie, "w", encoding="utf-8") as out:
        out.write("=========================================\n")
        out.write("RAPPORT D'ANALYSE DES TEXTES\n")
        out.write("=========================================\n\n")

        # Parcours des dossiers de catégories
        for cat in categories:
            chemin_cat = dossier_data / cat
            if not chemin_cat.exists():
                out.write(
                    f"--- Catégorie : {cat} (Dossier introuvable) ---\n\n"
                )
                continue

            out.write(f"--- Catégorie : {cat} ---\n")

            # Récupération de tous les fichiers .txt dans la catégorie
            fichiers = sorted(list(chemin_cat.glob("*.txt")))

            if not fichiers:
                out.write("Aucun fichier .txt trouvé dans ce dossier.\n\n")
                continue

            for chemin_txt in fichiers:
                out.write(f"Fichier : {chemin_txt.name}\n")
                try:
                    res = analyser_fichier(chemin_txt)
                    out.write(f"  - Nombre de mots : {res['nb_mots']}\n")
                    out.write(
                        f"  - Entropie de Shannon : {res['entropie']:.4f} bits/caractère\n"
                    )
                    out.write(
                        f"  - Couverture des phonèmes (uniques) : {res['phonemes_couvertures']}\n"
                    )
                    out.write(
                        f"    (Phonèmes trouvés : {' '.join(res['liste_phonemes'])})\n"
                    )
                    out.write(
                        f"  - Couverture des diphones (uniques) : {res['diphones_couvertures']}\n"
                    )
                except Exception as e:
                    out.write(f"  Erreur lors de l'analyse : {str(e)}\n")
                out.write("\n")

            out.write("-" * 40 + "\n\n")

    print(f"L'analyse est terminée. Le rapport a été généré ici : {fichier_sortie}")


if __name__ == "__main__":
    main()