"""
app/prediction/supervisor_manager.py

Gestionnaire des confirmations superviseur.

Rôle :
    Reçoit les actions du superviseur via l'interface web.
    Persiste dans t_supervisor_labels.
    Alimente t_training_dataset avec le snapshot des features au moment de la panne.

Trois cas couverts :
    1. confirm_prediction()  — superviseur confirme une alerte prédite (etait_predit=1)
    2. reject_prediction()   — superviseur marque une alerte comme fausse (est_fausse_alerte=1)
    3. add_manual_panne()    — superviseur saisit une panne non prédite (etait_predit=0)

Interaction avec le reste du backend :
    - Lit/écrit via get_connection() de app.core.database (même pattern que alert_manager)
    - Lit le snapshot des features via features_cache.get_snapshot()
    - N'interagit PAS avec le pipeline OPC-UA
"""

import logging
from datetime import datetime
from typing import Optional

from app.core.database import get_connection
from app.prediction import features_cache

logger = logging.getLogger(__name__)

# Liste ordonnée des colonnes features — doit correspondre exactement
# à BaseScenario.FEATURE_SNAPSHOT_KEYS et aux colonnes de t_training_dataset
FEATURE_COLUMNS = [
    "sommet_top1_slope_30min",
    "sommet_top2_slope_30min",
    "sommet_top1_pid_avg_15pts",
    "sommet_top2_pid_avg_15pts",
    "sommet_top1_zscore",
    "sommet_top2_zscore",
    "sommet_pid_top1_std_30min",
    "sommet_pid_top2_std_30min",
    "sommet_temp_minus_setpoint_top1",
    "sommet_temp_minus_setpoint_top2",
    "sommet_pression_warning_active",
    "sommet_overtemp_top1_active",
    "sommet_overtemp_top2_active",
    "sonotrode_energy_l1_slope",
    "sonotrode_energy_l2_slope",
    "sonotrode_power_l1_mean",
    "fond_bottom1_slope_30min",
    "fond_bottom2_slope_30min",
    "fond_bottom1_pid_avg_15pts",
    "fond_bottom2_pid_avg_15pts",
    "fond_bottom1_zscore",
    "fond_bottom2_zscore",
    "fond_pid_bottom1_std_30min",
    "fond_pid_bottom2_std_30min",
    "fond_temp_minus_setpoint_bottom1",
    "fond_temp_minus_setpoint_bottom2",
    "steril_zone_n_slope_30min",
    "steril_zone_n_zscore",
    "steril_stabilisation_active",
    "steril_zone1_pid_avg_15pts",
    "steril_zone2_pid_avg_15pts",
    "steril_zone1_pid_zscore",
    "steril_zone2_pid_zscore",
    "steril_pid_zone1_std_30min",
    "steril_pid_zone2_std_30min",
    "h2o2_pump_cmd_feedback_delta",
    "h2o2_alarm_active",
    "h2o2_pression_slope",
    "h2o2_pression_zscore",
    "ddf_vide_slope",
    "ddf_cip_active",
    "flowmetre_d_delta_std",
    "flowmetre_d_trend_slope",
    "flowmetre_interline_variance_ratio",
    "dosage_reject_rate_l1",
    "dosage_reject_rate_l2",
    "dosage_weight_error_l1",
    "dosage_weight_error_l2",
    "dosage_correction_l1",
    "dosage_correction_l2",
    "vanne_d_feedback_latency_mean",
    "vanne_d_feedback_latency_trend",
    "cuve_level_current",
    "cuve_level_slope",
    "doseur_compensation_l1",
    "doseur_compensation_l2",
    "doseur_compensation_delta_l1l2",
    "conv_speed_vs_cycle_ratio",
    "conv_lube_alarm_active",
    "conv_hours_since_last_lube",
    "rail_position_vs_setpoint",
    "rail_position_slope",
    "vent_run_ratio",
    "mandrin_fail_rate_l1",
    "mandrin_fail_rate_l2",
    "embrayage_trip_rate_trend",
    "chiller_temp_top_slope",
    "ligne_sortie_saturation_ratio",
]


class SupervisorManager:
    """
    Gère les confirmations superviseur et l'alimentation du dataset d'entraînement.

    Singleton global — même pattern que alert_manager.
    """

    def __init__(self):
        self._total_confirmed = 0
        self._total_rejected = 0
        self._total_manual = 0

    # =========================================================================
    # CAS 1 — Superviseur confirme une alerte prédite
    # =========================================================================

    def confirm_prediction(self, data: dict) -> Optional[int]:
        """
        Appelé quand le superviseur valide une alerte qui existait dans t_predictions.

        data doit contenir :
            machine_id      str
            prediction_id   int
            panne_label     str   (peut différer de panne_cible si superviseur corrige)
            module          str
            niveau_impact   str
            timestamp_panne str   (format ISO : '2025-05-01T14:35:00')
            confirme_par    str
            notes           str ou None

        Retourne le label_id inséré, ou None si erreur.
        """
        label_id = self._insert_label(
            machine_id=data["machine_id"],
            prediction_id=data["prediction_id"],
            etait_predit=True,
            panne_label=data["panne_label"],
            module=data["module"],
            niveau_impact=data["niveau_impact"],
            timestamp_panne=data["timestamp_panne"],
            est_fausse_alerte=False,
            confirme_par=data["confirme_par"],
            notes=data.get("notes"),
        )

        if label_id:
            self._insert_training_row(label_id, data["machine_id"], data["panne_label"])
            self._total_confirmed += 1
            logger.info(
                f"[SUPERVISOR_MANAGER] Confirmation enregistrée : "
                f"label_id={label_id} | prediction_id={data['prediction_id']} | "
                f"panne='{data['panne_label']}'"
            )

        return label_id

    # =========================================================================
    # CAS 2 — Superviseur marque une alerte comme fausse
    # =========================================================================

    def reject_prediction(self, data: dict) -> Optional[int]:
        """
        Appelé quand le superviseur dit que l'alerte était une fausse alarme.

        data doit contenir :
            machine_id      str
            prediction_id   int
            confirme_par    str
            notes           str ou None

        Retourne le label_id inséré, ou None si erreur.
        NB : on n'insère PAS dans t_training_dataset — une fausse alerte
             ne doit pas apprendre au modèle qu'il y a eu une panne.
        """
        label_id = self._insert_label(
            machine_id=data["machine_id"],
            prediction_id=data["prediction_id"],
            etait_predit=True,
            panne_label=None,
            module=None,
            niveau_impact=None,
            timestamp_panne=None,
            est_fausse_alerte=True,
            confirme_par=data["confirme_par"],
            notes=data.get("notes"),
        )

        if label_id:
            # Insérer dans t_training_dataset avec label "normal" pour apprendre l'état normal
            self._insert_training_row(label_id, data["machine_id"], "normal")
            self._total_rejected += 1
            logger.info(
                f"[SUPERVISOR_MANAGER] Fausse alerte enregistrée : "
                f"label_id={label_id} | prediction_id={data['prediction_id']} | "
                f"Dataset augmenté avec état 'normal' pour améliorer détection"
            )

        return label_id

    # =========================================================================
    # CAS 3 — Superviseur saisit une panne non prédite
    # =========================================================================

    def add_manual_panne(self, data: dict) -> Optional[int]:
        """
        Appelé quand une panne s'est produite sans qu'aucun scénario ne l'ait prédite.

        data doit contenir :
            machine_id      str
            panne_label     str
            module          str
            niveau_impact   str
            timestamp_panne str   (format ISO)
            confirme_par    str
            notes           str ou None

        Retourne le label_id inséré, ou None si erreur.
        """
        label_id = self._insert_label(
            machine_id=data["machine_id"],
            prediction_id=None,
            etait_predit=False,
            panne_label=data["panne_label"],
            module=data["module"],
            niveau_impact=data["niveau_impact"],
            timestamp_panne=data["timestamp_panne"],
            est_fausse_alerte=False,
            confirme_par=data["confirme_par"],
            notes=data.get("notes"),
        )

        if label_id:
            self._insert_training_row(label_id, data["machine_id"], data["panne_label"])
            self._total_manual += 1
            logger.info(
                f"[SUPERVISOR_MANAGER] Panne manuelle enregistrée : "
                f"label_id={label_id} | panne='{data['panne_label']}' | "
                f"machine={data['machine_id']}"
            )

        return label_id

    # =========================================================================
    # LECTURE — alertes en attente de validation
    # =========================================================================

    def get_pending_predictions(self, machine_id: str) -> list:
        """
        Retourne toutes les alertes de t_predictions qui n'ont pas encore
        été traitées par le superviseur (pas encore dans t_supervisor_labels).

        Utilisé par l'interface pour afficher la queue d'alertes.
        """
        sql = """
            SELECT
                p.id,
                p.scenario_nom,
                p.module,
                p.panne_cible,
                p.niveau,
                p.severite,
                p.message,
                p.temps_restant_min,
                p.shift,
                p.timestamp
            FROM t_predictions p
            WHERE p.machine_id = ?
              AND p.id NOT IN (
                  SELECT prediction_id
                  FROM t_supervisor_labels
                  WHERE prediction_id IS NOT NULL
              )
            ORDER BY p.timestamp DESC
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (machine_id,))
            cols = [col[0] for col in cursor.description]
            rows = [dict(zip(cols, row)) for row in cursor.fetchall()]
            cursor.close()
            conn.close()
            return rows

        except Exception as e:
            logger.error(
                f"[SUPERVISOR_MANAGER] Erreur lecture alertes en attente : {e}"
            )
            return []

    # =========================================================================
    # LECTURE — liste des pannes connues pour la liste déroulante
    # =========================================================================

    def get_known_pannes(self, machine_id: str) -> list:
        """
        Retourne les noms de pannes distincts déjà confirmés par le superviseur.
        Utilisé pour peupler la liste déroulante dans l'interface.
        """
        sql = """
            SELECT DISTINCT panne_label
            FROM t_supervisor_labels
            WHERE machine_id = ?
              AND panne_label IS NOT NULL
            ORDER BY panne_label ASC
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (machine_id,))
            rows = [row[0] for row in cursor.fetchall()]
            cursor.close()
            conn.close()
            return rows

        except Exception as e:
            logger.error(
                f"[SUPERVISOR_MANAGER] Erreur lecture pannes connues : {e}"
            )
            return []

    # =========================================================================
    # INSERTION t_supervisor_labels — méthode interne
    # =========================================================================

    def _insert_label(
        self,
        machine_id: str,
        prediction_id: Optional[int],
        etait_predit: bool,
        panne_label: Optional[str],
        module: Optional[str],
        niveau_impact: Optional[str],
        timestamp_panne: Optional[str],
        est_fausse_alerte: bool,
        confirme_par: str,
        notes: Optional[str],
    ) -> Optional[int]:
        """
        Insère une ligne dans t_supervisor_labels.
        Retourne l'id inséré, ou None si erreur.
        """
        # Conversion timestamp string → datetime si nécessaire
        ts_panne = None
        if timestamp_panne:
            try:
                ts_panne = datetime.fromisoformat(timestamp_panne)
            except ValueError:
                ts_panne = None

        sql = """
            INSERT INTO t_supervisor_labels (
                machine_id,
                prediction_id,
                etait_predit,
                panne_label,
                module,
                niveau_impact,
                timestamp_panne,
                est_fausse_alerte,
                confirme_par,
                notes,
                created_at
            )
            OUTPUT INSERTED.id
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, GETDATE())
        """

        params = (
            machine_id,
            prediction_id,
            1 if etait_predit else 0,
            panne_label,
            module,
            niveau_impact,
            ts_panne,
            1 if est_fausse_alerte else 0,
            confirme_par,
            notes,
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
                f"[SUPERVISOR_MANAGER] Erreur insertion t_supervisor_labels : {e}"
            )
            return None

    # =========================================================================
    # INSERTION t_training_dataset — méthode interne
    # =========================================================================

    def _insert_training_row(
        self,
        label_id: int,
        machine_id: str,
        panne_label: str,
    ) -> None:
        """
        Insère une ligne dans t_training_dataset.
        Lit le snapshot courant depuis features_cache.
        Les features absentes du cache sont stockées comme NULL.
        """
        snapshot = features_cache.get_snapshot(machine_id)

        feature_values = [snapshot.get(col) for col in FEATURE_COLUMNS]

        col_names = "label_id, machine_id, panne_label, " + ", ".join(FEATURE_COLUMNS)
        placeholders = ", ".join(["?"] * (3 + len(FEATURE_COLUMNS)))

        sql = f"""
            INSERT INTO t_training_dataset ({col_names})
            VALUES ({placeholders})
        """

        params = [label_id, machine_id, panne_label] + feature_values

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, params)
            conn.commit()
            cursor.close()
            conn.close()

            non_null = sum(1 for v in feature_values if v is not None)
            logger.info(
                f"[SUPERVISOR_MANAGER] Ligne dataset insérée : "
                f"label_id={label_id} | panne='{panne_label}' | "
                f"{non_null}/{len(FEATURE_COLUMNS)} features renseignées"
            )

        except Exception as e:
            logger.error(
                f"[SUPERVISOR_MANAGER] Erreur insertion t_training_dataset "
                f"(label_id={label_id}) : {e}"
            )

    # =========================================================================
    # STATS
    # =========================================================================

    def get_stats(self) -> dict:
        return {
            "total_confirmed": self._total_confirmed,
            "total_rejected": self._total_rejected,
            "total_manual": self._total_manual,
        }


# Singleton global — même pattern que alert_manager
supervisor_manager = SupervisorManager()