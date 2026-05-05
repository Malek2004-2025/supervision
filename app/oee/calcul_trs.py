"""
calcul_trs.py
Module de calcul du TRS (OEE) — RG250
Calcule le TRS journalier et l'insère dans t_oee.
Tables utilisées : t_machine_state, t_events, t_arrets_planifies, t_oee
"""

import logging
from datetime import datetime, date, timedelta
from typing import Dict, Any
from app.core.config import settings
from app.core.database import get_connection
from app.features.cache_manager import cache_manager


logger = logging.getLogger(__name__)


# ── Constantes ────────────────────────────────────────────────────────────────

MACHINE_ID            = "RG250"
TEMPS_CALENDAIRE_MIN  = 1440          # 24h × 60 — fixe, machine tourne en continu
CADENCE_THEORIQUE_H   = 3600.0        # unités/heure — à confirmer avec encadrant



# ── 1. ARRÊTS PLANIFIÉS ───────────────────────────────────────────────────────

def get_arrets_planifies(debut: datetime, fin: datetime) -> Dict[str, Any]:
    """
    Lit t_arrets_planifies et calcule le temps d'ouverture.
    Temps calendaire = 1440 min (fixe).
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT ISNULL(SUM(duree_minutes), 0)
        FROM t_arrets_planifies
        WHERE debut_arret >= ? AND fin_arret <= ?
    """, debut, fin)

    total_planifies = cursor.fetchone()[0]

    cursor.execute("""
        SELECT type_arret, debut_arret, fin_arret, duree_minutes, operateur
        FROM t_arrets_planifies
        WHERE debut_arret >= ? AND fin_arret <= ?
        ORDER BY debut_arret
    """, debut, fin)

    arrets = [
        {"type_arret": r[0], "debut_arret": r[1],
         "fin_arret": r[2], "duree_minutes": r[3], "operateur": r[4]}
        for r in cursor.fetchall()
    ]
    conn.close()

    tps_ouverture = TEMPS_CALENDAIRE_MIN - total_planifies

    return {
        "arrets":               arrets,
        "total_minutes":        round(total_planifies, 2),
        "temps_calendaire_min": TEMPS_CALENDAIRE_MIN,
        "temps_ouverture_min":  round(tps_ouverture, 2),
    }


# ── 2. ARRÊTS NON PLANIFIÉS ───────────────────────────────────────────────────

def get_arrets_non_planifies(debut: datetime, fin: datetime) -> Dict[str, Any]:
    """
    Détecte les arrêts non planifiés depuis le cache courant.

    Le backend alimente le cache avec la dernière valeur connue de chaque tag.
    On s'appuie donc sur les tags actifs en mémoire au lieu d'interroger t_events.
    """
    tags_non_planifies = ['M02104', 'M02132', 'M02134', 'M02138', 'M02136', 'M02137']

    actifs = []
    for tag in tags_non_planifies:
        tag_value = cache_manager.get_with_metadata(tag)
        if tag_value is None:
            continue

        valeur = tag_value.value
        if str(valeur).strip() not in ('1', 'true', 'True'):
            continue

        actifs.append((tag, tag_value.timestamp))

    if not actifs:
        return {"arrets": [], "nombre": 0, "total_minutes": 0.0}

    start_arret = min(ts for _, ts in actifs)
    end_arret = min(datetime.now(), fin)
    if end_arret <= start_arret:
        return {"arrets": [], "nombre": 0, "total_minutes": 0.0}

    duree_sec = (end_arret - start_arret).total_seconds()
    tag_actif = ", ".join(tag for tag, _ in actifs)

    arrets = [{
        "debut_arret":    start_arret,
        "fin_arret":      end_arret,
        "duree_secondes": round(duree_sec, 1),
        "duree_minutes":  round(duree_sec / 60, 2),
        "tag":            tag_actif,
    }]

    return {
        "arrets":        arrets,
        "nombre":        1,
        "total_minutes": round(duree_sec / 60, 2),
    }


# ── 3. DISPONIBILITÉ ─────────────────────────────────────────────────────────

def calculer_disponibilite(temps_ouverture_min: float,
                            arrets_non_planifies_min: float) -> Dict[str, float]:
    """
    Disponibilité = Temps fonctionnement / Temps ouverture
    """
    if temps_ouverture_min <= 0:
        return {"temps_fonctionnement_min": 0.0,
                "disponibilite": 0.0, "disponibilite_pct": 0.0}

    tps_fonctionnement = max(0, temps_ouverture_min - arrets_non_planifies_min)
    disponibilite      = tps_fonctionnement / temps_ouverture_min

    return {
        "temps_fonctionnement_min": round(tps_fonctionnement, 2),
        "disponibilite":            round(disponibilite, 4),
        "disponibilite_pct":        round(disponibilite * 100, 2),
    }


# ── 4. PERFORMANCE ───────────────────────────────────────────────────────────

def calculer_performance(debut: datetime, fin: datetime,
                          temps_fonctionnement_min: float) -> Dict[str, Any]:
    """
    Performance = Quantité produite / Quantité théorique
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Vitesse moyenne depuis t_oee (si déjà alimenté) ou t_events
    cursor.execute("""
        SELECT
            COUNT(*)  AS count_good,
            0         AS count_reject
        FROM t_events
        WHERE machine_id = ?
          AND event_type = 'PRODUCTION'
          AND timestamp >= ? AND timestamp <= ?
    """, MACHINE_ID, debut, fin)

    row               = cursor.fetchone()
    quantite_produite = row[0] or 0

    # Vitesse moyenne depuis t_machine_state ou t_oee
    cursor.execute("""
        SELECT ISNULL(AVG(CAST(valeur AS FLOAT)), 0)
        FROM t_events
        WHERE machine_id = ?
          AND tag_plc    = 'SPEED'
          AND timestamp >= ? AND timestamp <= ?
          AND ISNUMERIC(valeur) = 1
    """, MACHINE_ID, debut, fin)

    speed_avg = cursor.fetchone()[0] or 0
    conn.close()

    quantite_theorique = (temps_fonctionnement_min / 60) * CADENCE_THEORIQUE_H
    performance = quantite_produite / quantite_theorique if quantite_theorique > 0 else 0

    return {
        "quantite_produite":   quantite_produite,
        "quantite_theorique":  round(quantite_theorique, 0),
        "performance":         round(performance, 4),
        "performance_pct":     round(performance * 100, 2),
        "speed_avg":           round(speed_avg, 2),
    }


# ── 5. QUALITÉ ───────────────────────────────────────────────────────────────

def calculer_qualite(debut: datetime, fin: datetime) -> Dict[str, Any]:
    """
    Qualité = Conformes / Total produit
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            SUM(CASE WHEN event_type = 'PRODUCTION' THEN 1 ELSE 0 END),
            SUM(CASE WHEN event_type = 'REJECT'     THEN 1 ELSE 0 END)
        FROM t_events
        WHERE machine_id = ?
          AND timestamp >= ? AND timestamp <= ?
          AND event_type IN ('PRODUCTION', 'REJECT')
    """, MACHINE_ID, debut, fin)

    row           = cursor.fetchone()
    total_produit = row[0] or 0
    total_rejets  = row[1] or 0
    conn.close()

    total_conforme = total_produit - total_rejets
    qualite        = total_conforme / total_produit if total_produit > 0 else 0

    return {
        "total_produit":  total_produit,
        "total_rejets":   total_rejets,
        "total_conforme": total_conforme,
        "qualite":        round(qualite, 4),
        "qualite_pct":    round(qualite * 100, 2),
    }


# ── 6. INSERT dans t_oee ─────────────────────────────────────────────────────

def sauvegarder_trs(resultat: Dict[str, Any], debut: datetime):
    """
    Insère le résultat TRS calculé dans t_oee.
    """
    conn = get_connection()
    cursor = conn.cursor()

    r    = resultat
    dispo = r["disponibilite"]
    perf  = r["performance"]
    qual  = r["qualite"]
    trs   = r["trs"]

    cursor.execute("""
        INSERT INTO t_oee (
            machine_id, timestamp, periode,
            disponibilite, performance, qualite, oee,
            temps_run_minutes, temps_arret_minutes,
            count_good_total, count_reject_total,
            speed_avg, shift
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        MACHINE_ID,
        debut,
        "DAY",
        dispo["disponibilite"],
        perf["performance"],
        qual["qualite"],
        trs["valeur"],
        dispo["temps_fonctionnement_min"],
        r["temps"]["arrets_non_planifies_min"],
        qual["total_conforme"],
        qual["total_rejets"],
        perf["speed_avg"],
        None   # shift non utilisé — machine 24h/24
    )

    conn.commit()
    conn.close()
    print(f"  ✓ TRS sauvegardé dans t_oee pour {debut.strftime('%Y-%m-%d')}")


# ── 7. TRS COMPLET ───────────────────────────────────────────────────────────

def calculer_trs(debut: datetime, fin: datetime,
                 sauvegarder: bool = True) -> Dict[str, Any]:
    """
    Calcule le TRS complet et l'insère dans t_oee.

    TRS = Disponibilité × Performance × Qualité
    """
    # 1. Arrêts planifiés
    planifies     = get_arrets_planifies(debut, fin)

    # 2. Arrêts non planifiés
    non_planifies = get_arrets_non_planifies(debut, fin)

    # 3. Disponibilité
    dispo = calculer_disponibilite(
        planifies["temps_ouverture_min"],
        non_planifies["total_minutes"]
    )

    # 4. Performance
    perf = calculer_performance(debut, fin, dispo["temps_fonctionnement_min"])

    # 5. Qualité
    qual = calculer_qualite(debut, fin)

    # 6. TRS
    trs_valeur = dispo["disponibilite"] * perf["performance"] * qual["qualite"]

    resultat = {
        "periode": {
            "debut": debut.strftime("%Y-%m-%d %H:%M"),
            "fin":   fin.strftime("%Y-%m-%d %H:%M"),
        },
        "temps": {
            "calendaire_min":           TEMPS_CALENDAIRE_MIN,
            "ouverture_min":            planifies["temps_ouverture_min"],
            "fonctionnement_min":       dispo["temps_fonctionnement_min"],
            "arrets_planifies_min":     planifies["total_minutes"],
            "arrets_non_planifies_min": non_planifies["total_minutes"],
        },
        "disponibilite": dispo,
        "performance":   perf,
        "qualite":       qual,
        "trs": {
            "valeur":     round(trs_valeur, 4),
            "valeur_pct": round(trs_valeur * 100, 2),
        },
        "detail_arrets_planifies":     planifies["arrets"],
        "detail_arrets_non_planifies": non_planifies["arrets"],
    }

    # 7. Sauvegarder dans t_oee
    if sauvegarder:
        sauvegarder_trs(resultat, debut)

    return resultat


# ── 8. AFFICHAGE ─────────────────────────────────────────────────────────────

def afficher_trs(resultat: Dict[str, Any]):
    r = resultat
    print("\n" + "=" * 58)
    print("   RAPPORT TRS — GALDI RG250")
    print("=" * 58)
    print(f"\n  Journée : {r['periode']['debut'][:10]}")

    t = r["temps"]
    print(f"\n  TEMPS")
    print(f"  {'─' * 50}")
    print(f"  Temps calendaire          : {t['calendaire_min']:>8} min")
    print(f"  − Arrêts planifiés        : {t['arrets_planifies_min']:>8} min")
    print(f"  = Temps d'ouverture       : {t['ouverture_min']:>8} min")
    print(f"  − Arrêts non planifiés    : {t['arrets_non_planifies_min']:>8} min")
    print(f"  = Temps fonctionnement    : {t['fonctionnement_min']:>8} min")

    print(f"\n  TRS")
    print(f"  {'─' * 50}")
    print(f"  Disponibilité             : {r['disponibilite']['disponibilite_pct']:>7} %")
    print(f"  Performance               : {r['performance']['performance_pct']:>7} %")
    print(f"  Qualité                   : {r['qualite']['qualite_pct']:>7} %")
    print(f"  {'─' * 50}")
    print(f"  TRS                       : {r['trs']['valeur_pct']:>7} %")

    print(f"\n  PRODUCTION")
    print(f"  {'─' * 50}")
    print(f"  Quantité produite         : {r['performance']['quantite_produite']:>8}")
    print(f"  Quantité théorique        : {r['performance']['quantite_theorique']:>8}")
    print(f"  Rejets                    : {r['qualite']['total_rejets']:>8}")
    print(f"  Conformes                 : {r['qualite']['total_conforme']:>8}")
    print("=" * 58 + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Journée d'aujourd'hui — 00:00:00 → 23:59:59
    aujourd_hui = date.today()
    debut = datetime(aujourd_hui.year, aujourd_hui.month, aujourd_hui.day, 0, 0, 0)
    fin   = datetime(aujourd_hui.year, aujourd_hui.month, aujourd_hui.day, 23, 59, 59)

    resultat = calculer_trs(debut, fin, sauvegarder=True)
    afficher_trs(resultat)


class TrsCalculator:
    """
    Déclenche le calcul journalier du TRS une fois par jour.
    """

    def __init__(self):
        self._last_run_date: date | None = None

    def tick(self) -> None:
        """
        Appelé à chaque cycle pipeline depuis main.py.
        Calcule le TRS du jour précédent au passage à minuit.
        """
        now = datetime.now()

        if now.hour != 0:
            return

        target_date = now.date() - timedelta(days=1)
        if self._last_run_date == target_date:
            return

        debut = datetime(target_date.year, target_date.month, target_date.day, 0, 0, 0)
        fin = datetime(target_date.year, target_date.month, target_date.day, 23, 59, 59)

        try:
            resultat = calculer_trs(debut, fin, sauvegarder=True)
            self._last_run_date = target_date
            logger.info(
                f"[TRS] Calcul journalier terminé pour {target_date.isoformat()} : "
                f"{resultat['trs']['valeur_pct']} %"
            )
        except Exception as e:
            logger.error(f"[TRS] Erreur calcul journalier : {e}", exc_info=True)


trs_calculator = TrsCalculator()