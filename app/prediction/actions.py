"""
ACTIONS mapping for scenario labels -> recommended operator actions (French).

Used by alert formatting to provide a short actionable recommendation
for each predicted anomaly label.
"""

ACTIONS = {
    "derive_thermique_sommet":
        "Vérifier la chaufferette Top1/Top2 et son régulateur. Contrôler visuellement la zone sommet.",

    "derive_thermique_fond":
        "Vérifier le chauffage fond et le régulateur température. Inspecter la zone fond L1/L2.",

    "derive_debimetre":
        "Vérifier l'étalonnage du doseur concerné. Contrôler les connexions et capteurs du flowmètre.",

    "derive_flowmetre":
        "Vérifier l'étalonnage du doseur concerné. Contrôler les connexions et capteurs du flowmètre.",

    "niveau_bas_cuve":
        "Préparer le remplissage de la cuve produit. Alerter l'opérateur d'approvisionnement.",

    "niveau_produit_cuve":
        "Préparer le remplissage de la cuve produit. Alerter l'opérateur d'approvisionnement.",

    "defaillance_pompe_h2o2":
        "Inspecter la pompe H₂O₂ : clapets, filtre, alimentation et connexions électriques. Vérifier signaux de commande.",

    "pompe_h2o2":
        "Inspecter la pompe H₂O₂ : clapets, filtre, alimentation et connexions électriques. Vérifier signaux de commande.",

    "lubrification_convoyeur":
        "Vérifier le système de lubrification convoyeur. Contrôler la buse, la pompe et l'alimentation en lubrifiant.",

    "usure_embrayage_chaine":
        "Inspecter l'embrayage de sécurité chaîne. Contrôler jeu, usure et planifier maintenance préventive.",

    "embrayage_chaine":
        "Inspecter l'embrayage de sécurité chaîne. Contrôler jeu, usure et planifier maintenance préventive.",

    "pression_air_insuffisante":
        "Vérifier l'alimentation air comprimé, pressostats et vannes. Rechercher et colmater les fuites.",

    "pression_air_general":
        "Vérifier l'alimentation air comprimé, pressostats et vannes. Rechercher et colmater les fuites.",

    "derive_rail_inferieur":
        "Vérifier la position du rail inférieur et son système de réglage. Contrôler butées et capteurs de position.",

    "defaut_vide_ddf":
        "Inspecter le circuit de vide DDF : joints, vannes, filtres et pompe à vide. Vérifier la présence de fuites.",

    "vide_ddf":
        "Inspecter le circuit de vide DDF : joints, vannes, filtres et pompe à vide. Vérifier la présence de fuites.",

    "echec_chargement_mandrin":
        "Vérifier le système de chargement mandrin : capteurs de position, actionneurs et état du mandrin. Relancer test manuel.",

    "embrayage_mandrin":
        "Inspecter l'embrayage du mandrin : contrôles mécaniques, capteurs de fin de course et historicité des déclenchements.",

    "surcharge_ventilateurs":
        "Vérifier les ventilateurs concernés, nettoyez filtres, contrôler alimentation et roulements. Planifier maintenance si récurrent.",

    "derive_thermique_steril":
        "Vérifier la zone stérilisation : chauffages, sondes et régulateurs. Confirmer stabilisation et vérifier les overranges.",

    "pid_anormal_steril":
        "Vérifier le régulateur PID de la zone stérilisation : consignes, actionneurs et réponse système. Recalibrer si nécessaire.",

    "pid_anormal_sommet":
        "Vérifier le régulateur PID Top (consignes et actionneurs). Examiner les historiques PID et les saturations.",

    "pid_anormal_fond":
        "Vérifier le régulateur PID fond (consignes et actionneurs). Examiner les historiques PID et les saturations.",

    "pression_h2o2":
        "Vérifier la pression H₂O₂ : capteurs, lignes, vannes et pompe. Contrôler filtres et équilibrage L1/L2.",

    "derive_pression_h2o2":
        "Vérifier la pression H₂O₂ : capteurs, lignes, vannes et pompe. Contrôler filtres et équilibrage L1/L2.",

    "defaut_vide_ddf":
        "Inspecter le circuit de vide DDF : joints, vannes, filtres et pompe à vide. Vérifier la présence de fuites.",

    "normal":
        "Aucune action requise. Surveiller normalement.",
}


__all__ = ["ACTIONS"]
