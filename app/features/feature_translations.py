"""
Translations and simple interpretations for ML features.

Each entry maps a feature key to:
  - "nom": human-friendly French name
  - "interpretation": callable that receives the numeric value and
    returns a short French description.

This file is intended to be imported by reporting or alert formatting
code (e.g. to display readable feature names and quick interpretations).
"""

from typing import Callable, Dict, Any


def _fmt_minutes(v: Any) -> str:
    try:
        return f"{int(v)} min restantes"
    except Exception:
        return "inconnu"


TRANSLATIONS: Dict[str, Dict[str, Any]] = {
    "mandrin_fail_rate_l1": {
        "nom": "Taux d'échec mandrin L1",
        "interpretation": lambda v: (
            "critique (>=3%)" if v is not None and v >= 0.03 else
            "alerte (>=1%)" if v is not None and v >= 0.01 else
            "normal"
        ),
    },
    "mandrin_fail_rate_l2": {
        "nom": "Taux d'échec mandrin L2",
        "interpretation": lambda v: (
            "critique (>=3%)" if v is not None and v >= 0.03 else
            "alerte (>=1%)" if v is not None and v >= 0.01 else
            "normal"
        ),
    },
    "mandrin_fail_type1_l1_count": {
        "nom": "Compteur défaut mandrin type1 L1",
        "interpretation": lambda v: (f"{int(v)} occurrences" if v is not None else "inconnu"),
    },

    "embrayage_trip_count_24h": {
        "nom": "Nombre de déclenchements embrayage (24h)",
        "interpretation": lambda v: (
            "critique (>6/24h)" if v is not None and v > 6 else
            "alerte (>=3/24h)" if v is not None and v >= 3 else
            "normal"
        ),
    },
    "embrayage_trip_rate_trend": {
        "nom": "Tendance fréquence embrayage",
        "interpretation": lambda v: (
            "en forte hausse" if v is not None and v > 0.3 else
            "en hausse" if v is not None and v > 0.1 else
            "stable"
        ),
    },

    "sommet_top1_slope_30min": {
        "nom": "Température Top1 sommet",
        "interpretation": lambda v: (
            "en baisse rapide" if v is not None and v < -0.5 else
            "en baisse légère" if v is not None and v < -0.2 else
            "stable"
        ),
    },
    "sommet_top1_pid_avg_15pts": {
        "nom": "Régulateur Top1 sommet",
        "interpretation": lambda v: (
            "au maximum — chaufferette en limite" if v is not None and v > 0.90 else
            "très sollicité" if v is not None and v > 0.80 else
            "normal"
        ),
    },
    "sommet_top1_time_to_alarm_min": {
        "nom": "Temps avant alarme PLC Top1",
        "interpretation": lambda v: _fmt_minutes(v),
    },
    "sommet_top2_slope_30min": {
        "nom": "Température Top2 sommet",
        "interpretation": lambda v: (
            "en baisse rapide" if v is not None and v < -0.5 else
            "en baisse légère" if v is not None and v < -0.2 else
            "stable"
        ),
    },
    "sommet_top1_zscore": {
        "nom": "Z-score température Top1",
        "interpretation": lambda v: (
            "anomalie forte" if v is not None and abs(v) >= 3.2 else
            "anomalie" if v is not None and abs(v) >= 2.5 else
            "dans les normes"
        ),
    },
    "sommet_top2_zscore": {
        "nom": "Z-score température Top2",
        "interpretation": lambda v: (
            "anomalie forte" if v is not None and abs(v) >= 3.2 else
            "anomalie" if v is not None and abs(v) >= 2.5 else
            "dans les normes"
        ),
    },
    "sommet_pid_top1_std_30min": {
        "nom": "Std PID Top1 (30min)",
        "interpretation": lambda v: (
            "instable" if v is not None and v > 5.0 else "stable"
        ),
    },
    "sommet_pid_top2_std_30min": {
        "nom": "Std PID Top2 (30min)",
        "interpretation": lambda v: (
            "instable" if v is not None and v > 5.0 else "stable"
        ),
    },
    "sommet_pid_top1_mean_30min": {
        "nom": "Moyenne PID Top1 (30min)",
        "interpretation": lambda v: (f"{v:.1f}%" if v is not None else "inconnu"),
    },
    "sommet_top2_pid_avg_15pts": {
        "nom": "Régulateur Top2 sommet",
        "interpretation": lambda v: (
            "au maximum — chaufferette en limite" if v is not None and v > 0.90 else
            "très sollicité" if v is not None and v > 0.80 else
            "normal"
        ),
    },
    "sommet_temp_minus_setpoint_top1": {
        "nom": "Écart T° Top1 vs consigne",
        "interpretation": lambda v: (
            "en dessous consigne" if v is not None and v < -2.0 else
            "au-dessus consigne" if v is not None and v > 2.0 else
            "proche consigne"
        ),
    },
    "sommet_temp_minus_setpoint_top2": {
        "nom": "Écart T° Top2 vs consigne",
        "interpretation": lambda v: (
            "en dessous consigne" if v is not None and v < -2.0 else
            "au-dessus consigne" if v is not None and v > 2.0 else
            "proche consigne"
        ),
    },

    "fond_top1_slope_30min": {
        "nom": "Température Top fond 1",
        "interpretation": lambda v: (
            "en baisse rapide" if v is not None and v < -0.5 else
            "en baisse légère" if v is not None and v < -0.2 else
            "stable"
        ),
    },
    "fond_top2_slope_30min": {
        "nom": "Température Top fond 2",
        "interpretation": lambda v: (
            "en baisse rapide" if v is not None and v < -0.5 else
            "en baisse légère" if v is not None and v < -0.2 else
            "stable"
        ),
    },
    "fond_top1_pid_avg_15pts": {
        "nom": "Régulateur fond Top1",
        "interpretation": lambda v: (
            "au maximum" if v is not None and v > 0.90 else
            "sollicité" if v is not None and v > 0.80 else
            "normal"
        ),
    },
    "fond_top2_pid_avg_15pts": {
        "nom": "Régulateur fond Top2",
        "interpretation": lambda v: (
            "au maximum" if v is not None and v > 0.90 else
            "sollicité" if v is not None and v > 0.80 else
            "normal"
        ),
    },
    "fond_top1_time_to_alarm_min": {
        "nom": "Temps avant alarme PLC fond Top1",
        "interpretation": lambda v: _fmt_minutes(v),
    },
    "fond_top2_time_to_alarm_min": {
        "nom": "Temps avant alarme PLC fond Top2",
        "interpretation": lambda v: _fmt_minutes(v),
    },
    "fond_pid_top1_std_30min": {
        "nom": "Std PID fond Top1 (30min)",
        "interpretation": lambda v: ("instable" if v is not None and v > 5.0 else "stable"),
    },
    "fond_pid_top2_std_30min": {
        "nom": "Std PID fond Top2 (30min)",
        "interpretation": lambda v: ("instable" if v is not None and v > 5.0 else "stable"),
    },
    "fond_bottom1_pid_avg_15pts": {
        "nom": "Régulateur fond Bottom1 (15pts)",
        "interpretation": lambda v: ("élevé" if v is not None and v > 0.85 else "normal"),
    },
    "fond_bottom2_pid_avg_15pts": {
        "nom": "Régulateur fond Bottom2 (15pts)",
        "interpretation": lambda v: ("élevé" if v is not None and v > 0.85 else "normal"),
    },
    "fond_bottom1_zscore": {
        "nom": "Z-score Bottom1",
        "interpretation": lambda v: ("anomalie" if v is not None and abs(v) >= 2.5 else "ok"),
    },
    "fond_bottom2_zscore": {
        "nom": "Z-score Bottom2",
        "interpretation": lambda v: ("anomalie" if v is not None and abs(v) >= 2.5 else "ok"),
    },
    "fond_pid_bottom1_std_30min": {
        "nom": "Std PID Bottom1 (30min)",
        "interpretation": lambda v: ("instable" if v is not None and v > 5.0 else "stable"),
    },
    "fond_pid_bottom2_std_30min": {
        "nom": "Std PID Bottom2 (30min)",
        "interpretation": lambda v: ("instable" if v is not None and v > 5.0 else "stable"),
    },

    "steril_zone1_slope_30min": {
        "nom": "Pente Temp Z1 stéril (30min)",
        "interpretation": lambda v: ("en dérive" if v is not None and v < -0.2 else "stable"),
    },
    "steril_zone2_slope_30min": {
        "nom": "Pente Temp Z2 stéril (30min)",
        "interpretation": lambda v: ("en dérive" if v is not None and v < -0.2 else "stable"),
    },
    "steril_zone1_pid_avg": {
        "nom": "PID Zone1 stéril",
        "interpretation": lambda v: ("élevé" if v is not None and v > 0.85 else "normal"),
    },
    "steril_zone2_pid_avg": {
        "nom": "PID Zone2 stéril",
        "interpretation": lambda v: ("élevé" if v is not None and v > 0.85 else "normal"),
    },
    "steril_zone1_zscore": {
        "nom": "Z-score stéril Zone1",
        "interpretation": lambda v: ("anomalie" if v is not None and abs(v) >= 2.5 else "ok"),
    },
    "steril_zone2_zscore": {
        "nom": "Z-score stéril Zone2",
        "interpretation": lambda v: ("anomalie" if v is not None and abs(v) >= 2.5 else "ok"),
    },
    "steril_stabilisation_active": {
        "nom": "Phase de stabilisation stérilisation",
        "interpretation": lambda v: ("active" if v else "invalide" if v is None else "inactive"),
    },
    "steril_zone1_pid_avg_15pts": {
        "nom": "PID Zone1 stéril (15pts)",
        "interpretation": lambda v: ("au max" if v is not None and v > 0.90 else "normal"),
    },
    "steril_zone2_pid_avg_15pts": {
        "nom": "PID Zone2 stéril (15pts)",
        "interpretation": lambda v: ("au max" if v is not None and v > 0.90 else "normal"),
    },
    "steril_zone1_pid_zscore": {
        "nom": "Z-score PID Zone1 stéril",
        "interpretation": lambda v: ("anomalie" if v is not None and abs(v) >= 2.5 else "ok"),
    },
    "steril_zone2_pid_zscore": {
        "nom": "Z-score PID Zone2 stéril",
        "interpretation": lambda v: ("anomalie" if v is not None and abs(v) >= 2.5 else "ok"),
    },
    "steril_pid_zone1_std_30min": {
        "nom": "Std PID Zone1 stéril (30min)",
        "interpretation": lambda v: ("instable" if v is not None and v > 5.0 else "stable"),
    },
    "steril_pid_zone2_std_30min": {
        "nom": "Std PID Zone2 stéril (30min)",
        "interpretation": lambda v: ("instable" if v is not None and v > 5.0 else "stable"),
    },

    "sonotrode_energy_l1_slope": {
        "nom": "Pente énergie sonotrode L1",
        "interpretation": lambda v: ("usure probable" if v is not None and v > 0.0 else "stable"),
    },
    "sonotrode_energy_l2_slope": {
        "nom": "Pente énergie sonotrode L2",
        "interpretation": lambda v: ("usure probable" if v is not None and v > 0.0 else "stable"),
    },
    "sonotrode_power_l1_mean": {
        "nom": "Puissance sonotrode L1",
        "interpretation": lambda v: (f"{v:.1f}%" if v is not None else "inconnu"),
    },
    "sonotrode_power_l2_mean": {
        "nom": "Puissance sonotrode L2",
        "interpretation": lambda v: (f"{v:.1f}%" if v is not None else "inconnu"),
    },

    "flowmetre_D1_delta_mean": {
        "nom": "Doseur D1",
        "interpretation": lambda v: (
            "dérive positive — surdosage" if v is not None and v > 2 else
            "dérive négative — sous-dosage" if v is not None and v < -2 else
            "dans les normes"
        ),
    },
    "flowmetre_D1_trend_slope": {
        "nom": "Pente débit D1",
        "interpretation": lambda v: ("en dérive" if v is not None and abs(v) > 0.05 else "stable"),
    },
    "flowmetre_D1_variance_ratio": {
        "nom": "Variance D1 (ratio)",
        "interpretation": lambda v: ("instable" if v is not None and v > 2.0 else "ok"),
    },
    "flowmetre_interline_variance_ratio": {
        "nom": "Variance inter-doseurs",
        "interpretation": lambda v: ("déséquilibre" if v is not None and v > 1.5 else "ok"),
    },
    "flowmetre_D2_delta_mean": {
        "nom": "Doseur D2",
        "interpretation": lambda v: ("dérive" if v is not None and abs(v) > 2 else "ok"),
    },
    "flowmetre_D2_trend_slope": {
        "nom": "Pente débit D2",
        "interpretation": lambda v: ("en dérive" if v is not None and abs(v) > 0.05 else "stable"),
    },

    "cuve_time_to_threshold_min": {
        "nom": "Autonomie cuve produit",
        "interpretation": lambda v: _fmt_minutes(v),
    },
    "cuve_level_slope": {
        "nom": "Pente niveau cuve",
        "interpretation": lambda v: ("baisse rapide" if v is not None and v < -0.2 else "stable"),
    },

    "air_pression_ok": {
        "nom": "Pression air comprimé",
        "interpretation": lambda v: ("insuffisante" if v == 0 else "normale"),
    },
    "air_pression_nb_defauts_par_heure": {
        "nom": "Défauts pression / heure",
        "interpretation": lambda v: ("élevé" if v is not None and v >= 10 else "ok"),
    },
    "air_pression_nb_microcoupures": {
        "nom": "Microcoupures air / heure",
        "interpretation": lambda v: ("trop de microcoupures" if v is not None and v >= 5 else "ok"),
    },

    "ddf_vide_slope": {
        "nom": "Pente vide DDF",
        "interpretation": lambda v: ("en dégradation" if v is not None and v < -0.1 else "stable"),
    },
    "ddf_cip_active": {
        "nom": "CIP actif sur DDF",
        "interpretation": lambda v: ("CIP actif" if v else "inactif"),
    },
    "ddf_low_flow_cip1": {
        "nom": "Bas débit CIP1",
        "interpretation": lambda v: ("bas débit détecté" if v else "ok"),
    },

    "h2o2_pump_cmd_feedback_delta": {
        "nom": "Temps démarrage pompe H2O2 (ms)",
        "interpretation": lambda v: ("lent" if v is not None and v > 800 else "normal"),
    },
    "h2o2_pression_zscore": {
        "nom": "Z-score pression H2O2",
        "interpretation": lambda v: ("anomalie" if v is not None and abs(v) >= 2.5 else "ok"),
    },
    "h2o2_alarm_active": {
        "nom": "Alarme pompe H2O2 active",
        "interpretation": lambda v: ("alarme" if v else "ok"),
    },
    "h2o2_pression_current": {
        "nom": "Pression H2O2 actuelle",
        "interpretation": lambda v: (f"{v:.2f}" if v is not None else "inconnu"),
    },
    "h2o2_pression_slope": {
        "nom": "Pente pression H2O2",
        "interpretation": lambda v: ("en dérive" if v is not None and abs(v) > 0.5 else "stable"),
    },

    "conv_hours_since_last_lube": {
        "nom": "Dernière lubrification convoyeur",
        "interpretation": lambda v: (f"il y a {int(v)}h" if v is not None else "inconnu"),
    },
    "conv_lube_interval_hours": {
        "nom": "Intervalle lubrification (h)",
        "interpretation": lambda v: (f"{int(v)}h" if v is not None else "inconnu"),
    },
    "conv_embrayage_count_1h": {
        "nom": "Déclenchements embrayage /1h",
        "interpretation": lambda v: ("élevé" if v is not None and v >= 3 else "ok"),
    },
    "conv_embrayage_mtbf_decrease_ratio": {
        "nom": "Diminution MTBF embrayage",
        "interpretation": lambda v: ("forte baisse" if v is not None and v > 0.3 else "stable"),
    },

    "rail_position_vs_setpoint": {
        "nom": "Écart rail vs consigne",
        "interpretation": lambda v: ("hors consigne" if v is not None and abs(v) > 5.0 else "ok"),
    },
    "rail_position_slope": {
        "nom": "Pente position rail",
        "interpretation": lambda v: ("dérive" if v is not None and abs(v) >= 0.008 else "stable"),
    },

    "vent_run_ratio": {
        "nom": "Ratio fonctionnement ventilateurs",
        "interpretation": lambda v: ("élevé" if v is not None and v > 0.5 else "normal"),
    },
    "conv_temp_ambiante": {
        "nom": "Température ambiante convoyeur",
        "interpretation": lambda v: (f"{v:.1f}°C" if v is not None else "inconnu"),
    },

    # Métadonnées génériques utilisées dans certains mails prédictifs
    "temp_mesuree": {
        "nom": "Température mesurée",
        "interpretation": lambda v: (f"{v:.1f}°C" if v is not None else "inconnu"),
    },
    "consigne": {
        "nom": "Consigne",
        "interpretation": lambda v: (f"{v:.1f}°C" if v is not None else "inconnu"),
    },
    "pid_avg": {
        "nom": "PID moyen",
        "interpretation": lambda v: (f"{v:.1f}%" if v is not None else "inconnu"),
    },
    "pente": {
        "nom": "Pente",
        "interpretation": lambda v: (f"{v:.2f}" if v is not None else "inconnu"),
    },
    "zscore": {
        "nom": "Z-score",
        "interpretation": lambda v: (f"{v:.2f}" if v is not None else "inconnu"),
    },
}


__all__ = ["TRANSLATIONS"]
