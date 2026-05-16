"""
app/prediction/alert_manager.py

Gestionnaire des alertes de maintenance prédictive.

Rôle :
    Reçoit les PredictionResult des scénarios.
    Persiste les alertes dans t_predictions.
    Applique un anti-spam par scénario (évite les doublons toutes les X minutes).
    Déclenche les notifications SMTP pour sévérité WARNING et CRITICAL.

Anti-spam :
    Par défaut, un scénario ne peut émettre qu'une alerte par fenêtre
    de ALERT_COOLDOWN_MINUTES minutes pour éviter le flood.
    Les alertes CRITICAL ont une fenêtre plus courte.

Interaction avec le reste du backend :
    - Lit/écrit t_predictions via core.database (même pattern que les autres writers)
    - Appelle smtp.trigger_manager pour les notifications WARNING/CRITICAL
    - N'interagit PAS avec le pipeline principal (pas de modification d'objets PLC)
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Dict, Optional

from app.core.database import get_connection
from app.core.utils import get_shift
from app.prediction.base_scenario import PredictionResult

logger = logging.getLogger(__name__)

# Délai anti-spam par défaut entre deux alertes du même scénario (minutes)
ALERT_COOLDOWN_MINUTES: Dict[str, int] = {
    "INFO": 60,
    "WARNING": 30,
    "CRITICAL": 10,
}

# Scénarios exclus de l'envoi d'email
SCENARIOS_EXCLUDED_FROM_EMAIL = {
    "derive_thermique_sommet",
}


class AlertManager:
    """
    Gère la persistance et la déduplication des alertes prédictives.

    Singleton global — même pattern que les autres managers du projet.
    """

    def __init__(self):
        # Dernière alerte émise par scénario : { scenario_nom: datetime }
        self._last_alert: Dict[str, datetime] = {}

        # Colonnes réellement disponibles dans t_predictions
        self._prediction_columns_cache = None

        # Compteurs pour monitoring
        self._total_emitted = 0
        self._total_suppressed = 0

    # =========================================================================
    # POINT D'ENTRÉE PRINCIPAL
    # =========================================================================

    def process(self, result: PredictionResult, machine_id: str) -> Optional[int]:
        """
        Traite un PredictionResult issu d'un scénario.

        Séquence :
        1. Vérifie l'anti-spam — si trop récent, supprime silencieusement
        2. Insère dans t_predictions
        3. Déclenche SMTP si WARNING ou CRITICAL
        4. Retourne l'id inséré, ou None si supprimé

        Args:
            result     : PredictionResult retourné par un scénario
            machine_id : identifiant machine (ex: 'RG250')

        Returns:
            id de la ligne insérée dans t_predictions, ou None si anti-spam.
        """
        if not self._can_emit(result.scenario_nom, result.severite):
            self._total_suppressed += 1
            logger.debug(
                f"[ALERT_MANAGER] Anti-spam : {result.scenario_nom} "
                f"({result.severite}) supprimée"
            )
            return None

        prediction_id = self._insert(result, machine_id)

        if prediction_id:
            self._last_alert[result.scenario_nom] = datetime.now()
            self._total_emitted += 1
            logger.info(
                f"[ALERT_MANAGER] Alerte persistée : id={prediction_id} | "
                f"{result.scenario_nom} | {result.severite} | {result.composant}"
            )

            # Notification SMTP pour WARNING et CRITICAL (si scénario non exclus)
            if (
                result.severite in ("WARNING", "CRITICAL")
                and result.scenario_nom not in SCENARIOS_EXCLUDED_FROM_EMAIL
            ):
                self._notify_smtp(result, prediction_id, machine_id)

        return prediction_id

    # =========================================================================
    # ANTI-SPAM
    # =========================================================================

    def _can_emit(self, scenario_nom: str, severite: str) -> bool:
        """
        Vérifie si le scénario peut émettre une nouvelle alerte.
        Retourne True si aucune alerte récente ou si le délai est écoulé.
        """
        if scenario_nom not in self._last_alert:
            return True

        cooldown = ALERT_COOLDOWN_MINUTES.get(severite, 30)
        since = datetime.now() - self._last_alert[scenario_nom]

        return since >= timedelta(minutes=cooldown)

    def reset_cooldown(self, scenario_nom: str) -> None:
        """
        Réinitialise le cooldown d'un scénario.
        Utile après une confirmation superviseur (nouvelle panne = nouveau cycle).
        """
        if scenario_nom in self._last_alert:
            del self._last_alert[scenario_nom]
            logger.debug(f"[ALERT_MANAGER] Cooldown réinitialisé : {scenario_nom}")

    # =========================================================================
    # PERSISTANCE SQL
    # =========================================================================

    def _get_prediction_columns(self):
        """
        Retourne l'ensemble des colonnes présentes dans t_predictions.
        Cache le résultat pour éviter de requêter le schéma à chaque alerte.
        """
        if self._prediction_columns_cache is not None:
            return self._prediction_columns_cache

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT COLUMN_NAME
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_NAME = 't_predictions'
                """
            )
            columns = {row[0].lower() for row in cursor.fetchall()}
            cursor.close()
            conn.close()
            self._prediction_columns_cache = columns
        except Exception as e:
            logger.warning(f"[ALERT_MANAGER] Impossible de lire le schéma t_predictions : {e}")
            self._prediction_columns_cache = set()

        return self._prediction_columns_cache

    def _insert(self, result: PredictionResult, machine_id: str) -> Optional[int]:
        """
        Insère une alerte prédictive dans t_predictions.
        Retourne l'id inséré, ou None si erreur.
        """
        shift = get_shift(result.timestamp.hour)

        available_columns = self._get_prediction_columns()

        extra_columns = []
        extra_values = []

        meta = result.meta or {}

        if "source" in available_columns:
            extra_columns.append("source")
            extra_values.append(meta.get("source", "module"))

        if "score_confiance" in available_columns:
            extra_columns.append("score_confiance")
            extra_values.append(meta.get("score_confiance"))

        if "shap_top3" in available_columns:
            extra_columns.append("shap_top3")
            extra_values.append(json.dumps(meta.get("shap_top3", []), ensure_ascii=False))

        if "features_snapshot" in available_columns:
            extra_columns.append("features_snapshot")
            extra_values.append(json.dumps(meta.get("features_snapshot", {}), ensure_ascii=False))

        if "ml_label_original" in available_columns:
            extra_columns.append("ml_label_original")
            extra_values.append(meta.get("ml_label_original"))

        columns = [
            "machine_id",
            "timestamp",
            "scenario_nom",
            "module",
            "composant",
            "panne_cible",
            "niveau",
            "severite",
            "valeur_actuelle",
            "valeur_normale",
            "tendance",
            "temps_restant_min",
            "message",
            "shift",
        ] + extra_columns

        placeholders = ", ".join(["?" for _ in columns])
        sql = f"""
            INSERT INTO t_predictions (
                {', '.join(columns)}, created_at
            )
            OUTPUT INSERTED.id
            VALUES ({placeholders}, GETDATE())
        """

        params = (
            machine_id,
            result.timestamp,
            result.scenario_nom,
            result.module,
            result.composant,
            result.panne_cible,
            result.niveau,
            result.severite,
            result.valeur_actuelle,
            result.valeur_normale,
            result.tendance,
            result.temps_restant_min,
            result.message[:500],
            shift,
            *extra_values,
        )

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, params)
            row = cursor.fetchone()
            conn.commit()
            cursor.close()
            conn.close()

            return row[0] if row else None

        except Exception as e:
            logger.error(
                f"[ALERT_MANAGER] Erreur insertion t_predictions "
                f"({result.scenario_nom}) : {e}"
            )
            return None

    # =========================================================================
    # NOTIFICATION SMTP
    # =========================================================================

    def _format_email_body(
        self,
        result: PredictionResult,
        prediction_id: int,
    ) -> str:
        """
        Formate le corps de l'email selon le scénario.
        Affiche les données du `meta` si disponibles, sinon format générique.
        """
        lines = [
            f"Module       : {result.module}",
            f"Composant    : {result.composant}",
            f"Panne cible  : {result.panne_cible}",
            f"Sévérité     : {result.severite}",
        ]

        # Afficher les données du meta de manière lisible si disponibles
        if result.meta:
            lines.append("")
            # Dictionnaire de noms lisibles pour les clés meta
            meta_labels = {
                "temp_mesuree": "Température mesurée",
                "consigne": "Consigne",
                "pid_avg": "PID moyen",
                "valeur": "Valeur",
                "normal": "Normal",
                "pression": "Pression",
                "debit": "Débit",
                "tension": "Tension",
                "courant": "Courant",
                "temperature": "Température",
                "niveau": "Niveau",
                "vide": "Vide",
                "humidite": "Humidité",
            }
            
            for key, value in result.meta.items():
                if key in {"pente", "zscore"}:
                    continue
                if value is not None:
                    label = meta_labels.get(key, key.replace("_", " ").title())
                    if isinstance(value, float):
                        # Format nombres à 2 décimales
                        lines.append(f"{label:16} : {value:.2f}")
                    else:
                        lines.append(f"{label:16} : {value}")

        # Données standards
        lines.append("")
        lines.append(f"Valeur       : {result.valeur_actuelle} (normale : {result.valeur_normale})")
        lines.append(f"Tendance     : {result.tendance:.4f}")
        
        if result.temps_restant_min is not None:
            lines.append(f"Temps restant: {result.temps_restant_min:.0f} min")
        else:
            lines.append("Temps restant: N/A")

        lines.append("")
        lines.append(f"Message      : {result.message}")
        lines.append("")
        lines.append(f"Timestamp    : {result.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Prediction ID: {prediction_id}")

        return "\n".join(lines)

    def _notify_smtp(
        self,
        result: PredictionResult,
        prediction_id: int,
        machine_id: str,
    ) -> None:
        """
        Déclenche une notification email pour les alertes WARNING/CRITICAL.
        Envoie pour toutes les sources (modules, ML, etc.).
        Import local pour éviter dépendance circulaire.
        """
        try:
            from app.smtp.trigger_manager import trigger_manager

            trigger_manager.notify_prediction(
                prediction_id=prediction_id,
                prediction=result,
            )

        except Exception as e:
            logger.warning(
                f"[ALERT_MANAGER] Notification SMTP échouée "
                f"({result.scenario_nom}) : {e}"
            )

    # =========================================================================
    # STATS
    # =========================================================================

    def get_stats(self) -> dict:
        return {
            "total_emitted": self._total_emitted,
            "total_suppressed": self._total_suppressed,
            "active_cooldowns": len(self._last_alert),
            "cooldown_by_scenario": {
                nom: str(dt) for nom, dt in self._last_alert.items()
            },
        }


# Singleton global
alert_manager = AlertManager()