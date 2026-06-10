# Dataset Accents — Sélection des Sessions d'Enregistrement

## Corpus

Le corpus contient 4 catégories inspirées du Trivial Pursuit :

- Personnalités
- Culture générale
- Nature
- Sport

4 textes par catégorie, 16 au total. Les textes sont issus de Wikipédia ou générés par Gemini, l'idée étant d'être descriptif et de couvrir au maximum l'espace des phonèmes. Chaque texte cible ~250 mots, ce qui correspond à environ 1min30 de lecture — testé empiriquement avec Antonella, avec et sans accent.

Note sur le jeu de phonèmes : /ɲ/ et /ɥ/ ont été retirés de l'analyse. eSpeak (l'engine de phonémisation utilisé) les décompose respectivement en /ny/ et /yi/ — testé empiriquement. C'est apparemment une pratique courante en TTS (à confirmer par source).

---

## Sélection des sessions

Chaque session d'enregistrement = 4 textes, 1 par catégorie. La question c'est : quels textes associer dans chaque session pour maximiser la variété phonétique ?

Avec 4 textes par catégorie, on a **(4!)⁴ = 331 776** combinaisons possibles, assez petit pour être analysé en brute force. L'approche retenue évalue toutes les combinaisons simultanément sur les 4 sessions (plutôt que session par session, ce qui serait myope) et sélectionne l'assignation qui maximise un score global.

---

## Critères d'optimisation testés

**Diversité**: maximiser le nombre de phonèmes distincts par session. Résultat : 331 776 ex-æquo sur 331 776. Chaque texte couvre déjà tous les phonèmes cibles, donc ce critère ne discrimine pas du tout. Éliminé.

**Entropie de Shannon**: maximiser l'équilibre de la distribution phonémique par session. Discriminant (24 combinaisons optimales sur 331 776).

**Entropie + Diphones**: score combiné entre l'entropie et la couverture des diphones (paires de phonèmes consécutifs), avec un paramètre α pour ajuster l'équilibre entre les deux. Testé à α = 0, 0.2, 0.5 et 0.8 (α = 1 = entropie pure, α = 0 = diphones purs).

### Résultats

| Métrique | Entropie | α = 0.8 | α = 0.5 | α = 0.2 | α = 0 |
|---|---|---|---|---|---|
| Couverture phonémique (min) | 100% | 100% | 100% | 100% | 100% |
| Dispersion (CV) | 0.718 | 0.720 | 0.722 | 0.722 | 0.722 |
| Phonèmes vulnérables (< 3 occ.) | 0 | 0 | 0 | 0 | 0 |
| KL divergence vs français parlé | 0.1917 | 0.1923 | 0.1946 | 0.1946 | 0.1946 |
| Wasserstein vs français parlé | 3.2859 | 3.2843 | 3.2868 | 3.2868 | 3.2868 |
| Couverture diphones (moy.) | 51.9% | 52.2% | 52.4% | 52.4% | 52.4% |
| Ex-æquo | 24 / 331 776 | 24 / 331 776 | 24 / 331 776 | 24 / 331 776 | 24 / 331 776 |

**Méthode retenue : α = 0.8.** À α ≤ 0.5, on gagne +0.5% de diphones mais le coût en KL est ~5x plus élevé qu'à α = 0.8 (+0.0029 vs +0.0006 bits). Le compromis est meilleur à 0.8.

---

## Vraisemblance par rapport au français parlé

Pour vérifier que les sessions ressemblent à du français naturel, la distribution phonémique est comparée à une référence via deux métriques :

- **KL divergence** — écart absolu entre les deux distributions. ~0.19 bits.
- **Wasserstein** — coût de transport pour aligner les deux distributions, moins sensible aux petits écarts locaux.

Les fréquences de référence sont des approximations de la littérature (fournies par Claude). Pour être vraiment rigoureux il faudrait les calculer sur un vrai corpus de parole: OpenSubtitles (sous-titres de films/séries, projet OPUS) serait une option envisageable.

---

## Couverture des diphones

Un phonème ne se prononce pas pareil selon son contexte -> la coarticulation. D'où l'intérêt de regarder les diphones (paires de phonèmes consécutifs) en plus des phonèmes isolés.

Espace théorique : 33² = **1 089 diphones possibles**. Les sessions atteignent ~52% de couverture.

Le test à α = 0 (maximisation pure des diphones) montre que quelle que soit la combinaison, on ne dépasse pas ~52-53%. **L'optimisation de l'assignation ne peut gagner que ~0.5% sur ce plafond**. Pour aller plus loin il faudrait des textes plus longs ou plus nombreux. À confirmer en comparant avec les fréquences de diphones d'OpenSubtitles.

