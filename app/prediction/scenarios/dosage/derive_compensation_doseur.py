"""
app/prediction/scenarios/dosage/derive_compensation_doseur.py

Scénario : Dérive compensation doseur
Module   : Dosage
Niveau   : Niv3 — dérive silencieuse, aucun arrêt PLC

Problème :
    Le PLC corrige automatiquement le dosage via R02355 (L1) et R02455 (L2).
    La correction augmente progressivement sans alarme visible.
    Le poids final reste correct mais la machine cache une usure croissante.

Détection :
    - Pente de R02355/R02455 sur 30 min et 4h
    - Comparaison inter-doseurs L1 vs L2
    - Alerte si dérive soutenue au-delà des seuils

Tags clés : R02355, R02455, M00175, M00703
"""

from typing import Optional

from app.prediction.base_scenario import BaseScenario, PredictionResult

# Fenêtres d'analyse
WINDOW_SHORT_S = 1800    # 30 minutes
WINDOW_LONG_S  = 14400   # 4 heures

# Seuils de dérive (unités PLC — impulsions)
SEUIL_WARNING_ABS  = 50    # écart absolu WARNING
SEUIL_CRITICAL_ABS = 100   # écart absolu CRITICAL
SEUIL_PENTE_WARNING  = 0.02   # impulsions/seconde — dérive progressive
SEUIL_PENTE_CRITICAL = 0.05

# Déséquilibre L1 vs L2 (ratio)
SEUIL_DESEQUILIBRE = 2.0   # L1 dérive 2× plus vite que L2


class DeriveCompensationDoseur(BaseScenario):

    scenario_nom  = "derive_compensation_doseur"
    module        = "dosage"
    panne_cible   = "Volume doseur"
    niveau        = "Niv3"
    tags_required = ["R02355", "R02455", "M00175", "M00703"]

    def __init__(self):
        super().__init__()
        self.doseur_compensation_l1 = None
        self.doseur_compensation_l2 = None
        self.doseur_compensation_delta_l1l2 = None

    def is_active(self, cache) -> bool:
        return self._read_bool(cache, "M00175") and self._read_bool(cache, "M00703")

    def compute(self, cache, tag_history) -> Optional[PredictionResult]:
        # Lecture et alimentation historique
        val_l1 = self._feed_history_from_cache(cache, tag_history, "R02355", WINDOW_SHORT_S)
        val_l2 = self._feed_history_from_cache(cache, tag_history, "R02455", WINDOW_SHORT_S)

        if val_l1 is None and val_l2 is None:
            return None

        # Vérifier assez de données
        if not tag_history.has_enough_data("R02355") and not tag_history.has_enough_data("R02455"):
            return None

        stats_l1 = tag_history.get_stats_for("R02355")
        stats_l2 = tag_history.get_stats_for("R02455")

        self.doseur_compensation_l1 = val_l1
        self.doseur_compensation_l2 = val_l2
        self.doseur_compensation_delta_l1l2 = (val_l1 - val_l2) if (val_l1 is not None and val_l2 is not None) else None

        results = []

        for ligne, stats, val in [("L1", stats_l1, val_l1), ("L2", stats_l2, val_l2)]:
            if stats is None or not stats.enough_data or val is None:
                continue

            slope = stats.slope  # impulsions/seconde
            abs_val = abs(val)

            # Déterminer sévérité
            if abs_val >= SEUIL_CRITICAL_ABS or abs(slope) >= SEUIL_PENTE_CRITICAL:
                severite = "CRITICAL"
            elif abs_val >= SEUIL_WARNING_ABS or abs(slope) >= SEUIL_PENTE_WARNING:
                severite = "WARNING"
            else:
                continue  # pas d'alerte

            t_restant = self._estimate_time_remaining(
                current_value=abs_val,
                threshold=SEUIL_CRITICAL_ABS,
                slope_per_second=slope,
            )

            results.append(self._build_result(
                composant=f"Doseur {ligne}",
                severite=severite,
                valeur_actuelle=val,
                valeur_normale=0.0,
                tendance=slope * 60,  # /minute pour lisibilité
                temps_restant_min=t_restant,
                message=(
                    f"Correction doseur {ligne} = {val:.1f} impulsions | "
                    f"pente = {slope*60:.3f}/min | "
                    f"dérive {'critique' if severite == 'CRITICAL' else 'progressive'}"
                ),
            ))

        # Retourner l'alerte la plus sévère
        if not results:
            return None
        critical = [r for r in results if r.severite == "CRITICAL"]
        return critical[0] if critical else results[0]

    def build_message_simple(self, result):
        """
        Construit un message métier lisible à partir du résultat de prédiction.
        
        Variables dynamiques:
        - {X} → result.meta.get("minutes", 0)
        - {L} → result.meta.get("ligne", "?")
        - {D} → result.meta.get("doseur", "?")
        - {N} → result.meta.get("zone", "?")
        """
        msg = "L'écart de volume entre les deux lignes de dosage est anormal."
        
        # Remplacer {X} par les minutes
        if "{X}" in msg:
            minutes = result.meta.get("minutes", 0)
            msg = msg.replace("{X}", str(int(minutes)))
        
        # Remplacer {L} par la ligne
        if "{L}" in msg:
            ligne = result.meta.get("ligne", "?")
            msg = msg.replace("{L}", str(ligne))
        
        # Remplacer {D} par le doseur
        if "{D}" in msg:
            doseur = result.meta.get("doseur", "?")
            msg = msg.replace("{D}", str(doseur))
        
        # Remplacer {N} par la zone
        if "{N}" in msg:
            zone = result.meta.get("zone", "?")
            msg = msg.replace("{N}", str(zone))
        
        return msg