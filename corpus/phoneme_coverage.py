from collections import Counter
import seaborn as sns
import matplotlib.pyplot as plt

FRENCH_REF = [
    'a', 'i', 'y', 'u', 'e', 'ɛ', 'ø', 'œ', 'o', 'ɔ', 'ə',  # Voyelles
    'ɛ̃', 'ɑ̃', 'ɔ̃', 'œ̃',                                    # Nasales
    'p', 'b', 't', 'd', 'k', 'ɡ', 'f', 'v', 's', 'z',       # Consonnes
    'ʃ', 'ʒ', 'ʁ', 'l', 'm', 'n', #'ɲ',                      # Consonnes suite
    'j', 'w', #'ɥ'                                           # Semi-voyelles
]

def plot_phoneme_coverage(distribution: Counter, save_path: str = None):
    """Génère un histogramme avec un ordre de phonèmes fixe pour permettre la comparaison."""
    
    # On extrait les comptes en suivant STRICTEMENT l'ordre défini ci-dessus
    counts = [distribution.get(p, 0) for p in FRENCH_REF]
    
    # Code couleur fixe : bleu si présent, rouge si absent
    colors = ['#3498db' if count > 0 else '#e74c3c' for count in counts]

    # Création du graphique
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, 10)) # Un peu plus haut pour bien espacer
    
    # Barplot horizontal
    bars = ax.barh(FRENCH_REF, counts, color=colors, edgecolor='black', height=0.6)
    
    # On inverse l'axe pour lire de haut en bas (de 'a' jusqu'à 'ɥ')
    ax.invert_yaxis()  
    
    # Titres et labels
    ax.set_title("Corpus Phonological Profile", fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel("Number of appearance", fontsize=12, labelpad=10)
    ax.set_ylabel("Phonemes (API)", fontsize=12, labelpad=10)
    
    # Ajout des étiquettes textuelles
    for bar in bars:
        width = bar.get_width()
        if width > 0:
            ax.text(width + 0.3, bar.get_y() + bar.get_height()/2, f'{int(width)}', 
                    va='center', ha='left', fontsize=10, fontweight='bold', color='#2c3e50')
        else:
            ax.text(0.3, bar.get_y() + bar.get_height()/2, '0 (MISSING)', 
                    va='center', ha='left', fontsize=9, color='#c0392b', fontweight='semibold')

    # Ajout de lignes de démarcation subtiles pour séparer visuellement les familles (Optionnel)
    # Voyelles orales (indices 0 à 10), Nasales (11 à 14), Consonnes (15 à 31)...
    ax.axhline(y=10.5, color='gray', linestyle='--', alpha=0.5) # Séparateur Voyelles Orales / Nasales
    ax.axhline(y=14.5, color='gray', linestyle='--', alpha=0.5) # Séparateur Nasales / Consonnes
    ax.axhline(y=31.5, color='gray', linestyle='--', alpha=0.5) # Séparateur Consonnes / Semi-voyelles

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()







def calculate_coverage(distribution:Counter) -> dict:
    observed_phonemes = set(distribution.keys())

    ref_set = set(FRENCH_REF)
    covered = observed_phonemes.intersection(ref_set)
    missing = ref_set.difference(observed_phonemes)

    coverage_percentage = (len(covered) / len(FRENCH_REF)) * 100

    return {
        "coverage_percentage": round(coverage_percentage, 2),
        "covered_phonemes": len(covered),
        "total_reference_count": len(FRENCH_REF),
        "missing_phonemes": sorted(list(missing)),
        "oberved_outside_reference": sorted(list(observed_phonemes.difference(FRENCH_REF)))
    }

if __name__ == "__main__":
    from text_analysis import analyze_phoneme_distribution
    phrases = [
        "Bad Bunny est un artiste originaire de Porto Rico devenu l’une des figures majeures de la musique contemporaine. Né en 1994, il s’impose rapidement grâce à un style mêlant rap, musiques urbaines et influences caribéennes. Sa voix grave, son rythme particulier et sa manière très libre d’interpréter ses morceaux lui permettent de se distinguer dans un univers musical déjà très compétitif. Avant de connaître le succès, il travaillait dans un supermarché tout en diffusant ses créations sur internet. Ses premières productions attirent rapidement l’attention de producteurs et d’artistes influents, ce qui accélère sa carrière. En quelques années seulement, il devient l’un des chanteurs les plus écoutés au monde et participe à l’évolution de la musique latino-américaine sur la scène internationale. Au-delà de sa musique, Bad Bunny est également connu pour son apparence originale et son goût pour des vêtements souvent extravagants ou inattendus. Il utilise fréquemment la mode comme moyen d’expression personnelle et refuse de se limiter aux codes traditionnels de l’industrie musicale. Cette liberté artistique contribue fortement à son image publique. Ses concerts sont réputés pour leur énergie et leur mise en scène spectaculaire. Jeux de lumière, effets visuels, décors imposants et ambiance festive attirent un public très large. Il aborde aussi régulièrement des sujets sociaux et culturels liés à l’identité, à la jeunesse et aux inégalités. Aujourd’hui, Bad Bunny occupe une place importante dans la musique mondiale et influence une nouvelle génération d’artistes bien au-delà du monde hispanophone."
        ]
    
    dist = analyze_phoneme_distribution(phrases)
    stats = calculate_coverage(dist)
    print(f"Phoneme coverage: {stats['coverage_percentage']}% ")
    print(f"Covered phonemes: {stats['covered_phonemes']} / {stats['total_reference_count']}")
    if stats['missing_phonemes']:
        print(f"Missing phonemes: {stats['missing_phonemes']}")
    
    plot_phoneme_coverage(dist, "phoneme_coverage.pdf")