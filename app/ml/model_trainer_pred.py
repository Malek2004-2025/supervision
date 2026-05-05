"""Model trainer — entraîne XGBoost + Random Forest sur les données historiques.

Place : app/ml/model_trainer.py  (remplace ou complète l'existant)

Usage :
    python -m app.ml.model_trainer
    python -m app.ml.model_trainer --min-incidents 30  (pour tests avec peu de données)

Ce script :
  1. Lit t_predictive_features (snapshots par minute)
  2. Lit t_incidents (incidents confirmés uniquement)
  3. Associe chaque incident aux features des 4h qui le précèdent
  4. Construit les exemples négatifs (périodes sans incident)
  5. Entraîne XGBoost ET Random Forest
  6. Compare les deux sur un jeu de test
  7. Sauvegarde le meilleur modèle en .pkl
  8. Génère un rapport de performance

Nécessite : pip install xgboost scikit-learn pandas numpy
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Fenêtre de features avant un incident (4h avant, en excluant les 30 dernières minutes)
FEATURE_WINDOW_HOURS   = 4
FEATURE_EXCLUDE_MINUTES = 30  # trop proche de l'incident = fuite de données

# Fenêtre de sécurité après un incident pour les exemples négatifs
NEGATIVE_SAFETY_HOURS  = 2

# Labels possibles
LABEL_NO_INCIDENT = "PAS_DE_PANNE"

# Colonnes features (correspondant à t_predictive_features)
FEATURE_COLUMNS = [
    "s1_correction_l1", "s1_correction_l2",
    "s1_slope_30m_l1", "s1_slope_30m_l2",
    "s1_slope_4h_l1", "s1_slope_4h_l2",
    "s1_wear_percent_l1",
    "s2_weight_error_l1", "s2_weight_error_l2",
    "s2_reject_rate_l1", "s2_reject_rate_l2",
    "s2_zscore_l1", "s2_zscore_l2",
    "s3_max_deviation_c", "s3_max_slope_c_per_min", "s3_min_time_to_alarm",
    "s4_max_zscore", "s4_max_zscore_avg",
    "s5_level_percent", "s5_time_remaining_min", "s5_consumption_per_min",
    "s9_position_mm", "s9_slope_mm_per_min", "s9_time_to_limit_min", "s9_r2",
    "speed_ratio", "active_alarms_count",
]

MODEL_OUTPUT_DIR = Path("app/ml/models")
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Lecture base de données
# ---------------------------------------------------------------------------

def _get_connection():
    """Importe get_connection depuis l'app seulement si disponible."""
    try:
        from app.core.database import get_connection
        return get_connection()
    except ImportError:
        raise RuntimeError(
            "Impossible d'importer app.core.database. "
            "Lance ce script depuis la racine du projet."
        )


def load_features_from_db() -> pd.DataFrame:
    """Charge tous les snapshots depuis t_predictive_features."""
    logger.info("Chargement des features depuis t_predictive_features...")
    sql = f"""
        SELECT snapshot_at, {', '.join(FEATURE_COLUMNS)}
        FROM t_predictive_features
        ORDER BY snapshot_at ASC
    """
    conn = _get_connection()
    df = pd.read_sql(sql, conn)
    conn.close()

    df["snapshot_at"] = pd.to_datetime(df["snapshot_at"])
    logger.info(f"  {len(df)} snapshots chargés ({df['snapshot_at'].min()} → {df['snapshot_at'].max()})")
    return df


def load_incidents_from_db(min_incidents: int = 50) -> pd.DataFrame:
    """Charge les incidents confirmés depuis t_incidents."""
    logger.info("Chargement des incidents confirmés depuis t_incidents...")
    sql = """
        SELECT id, timestamp_incident, subsystem
        FROM t_incidents
        WHERE confirmed = 1
        ORDER BY timestamp_incident ASC
    """
    conn = _get_connection()
    df = pd.read_sql(sql, conn)
    conn.close()

    df["timestamp_incident"] = pd.to_datetime(df["timestamp_incident"])
    logger.info(f"  {len(df)} incidents confirmés chargés")

    if len(df) < min_incidents:
        raise ValueError(
            f"Pas assez d'incidents confirmés : {len(df)} < {min_incidents}. "
            f"Continuer la collecte de données avant d'entraîner le modèle."
        )

    # Distribution par sous-système
    dist = df["subsystem"].value_counts()
    logger.info(f"  Distribution : {dist.to_dict()}")
    return df


# ---------------------------------------------------------------------------
# Construction du dataset
# ---------------------------------------------------------------------------

def _aggregate_window(window_df: pd.DataFrame) -> Dict[str, float]:
    """
    Agrège une fenêtre temporelle de snapshots en un vecteur de features.
    Stratégie : mean pour les valeurs stables, max pour les pics d'anomalie.
    """
    agg = {}
    for col in FEATURE_COLUMNS:
        if col not in window_df.columns:
            agg[col] = 0.0
            continue

        series = window_df[col].dropna()
        if series.empty:
            agg[col] = 0.0
            continue

        # Pour les Z-scores et pentes → prendre le max (pic d'anomalie)
        if any(kw in col for kw in ["zscore", "slope", "wear"]):
            agg[col] = float(series.max())
        # Pour les niveaux et compteurs → prendre la moyenne
        else:
            agg[col] = float(series.mean())

    return agg


def build_positive_examples(
    features_df: pd.DataFrame,
    incidents_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Pour chaque incident confirmé, extrait la fenêtre de features précédente.
    Label = subsystem de l'incident.
    """
    rows = []
    window = timedelta(hours=FEATURE_WINDOW_HOURS)
    exclude = timedelta(minutes=FEATURE_EXCLUDE_MINUTES)

    for _, incident in incidents_df.iterrows():
        t_incident = incident["timestamp_incident"]
        t_start    = t_incident - window
        t_end      = t_incident - exclude

        window_df = features_df[
            (features_df["snapshot_at"] >= t_start) &
            (features_df["snapshot_at"] <= t_end)
        ]

        if len(window_df) < 10:
            logger.warning(
                f"Incident {incident['id']} à {t_incident} : "
                f"seulement {len(window_df)} snapshots dans la fenêtre — ignoré"
            )
            continue

        agg = _aggregate_window(window_df)
        agg["label"] = incident["subsystem"]
        agg["incident_id"] = incident["id"]
        agg["incident_time"] = t_incident.isoformat()
        rows.append(agg)

    logger.info(f"  {len(rows)} exemples positifs construits")
    return pd.DataFrame(rows)


def build_negative_examples(
    features_df: pd.DataFrame,
    incidents_df: pd.DataFrame,
    ratio: int = 2,
) -> pd.DataFrame:
    """
    Construit des exemples négatifs (PAS_DE_PANNE) en prélevant des fenêtres
    aléatoires loin de tout incident.

    ratio : nombre d'exemples négatifs par exemple positif
    """
    # Créer un masque des périodes "dangereuses" (autour d'un incident)
    danger_periods = []
    for _, inc in incidents_df.iterrows():
        t = inc["timestamp_incident"]
        danger_periods.append((
            t - timedelta(hours=FEATURE_WINDOW_HOURS),
            t + timedelta(hours=NEGATIVE_SAFETY_HOURS),
        ))

    def _is_safe(t_start: pd.Timestamp, t_end: pd.Timestamp) -> bool:
        for d_start, d_end in danger_periods:
            if not (t_end < d_start or t_start > d_end):
                return False
        return True

    window = timedelta(hours=FEATURE_WINDOW_HOURS)
    exclude = timedelta(minutes=FEATURE_EXCLUDE_MINUTES)

    # Candidats : toutes les heures pleines dans les données
    t_min = features_df["snapshot_at"].min()
    t_max = features_df["snapshot_at"].max()

    candidates = []
    current = t_min + window
    while current <= t_max:
        t_start = current - window
        t_end   = current - exclude
        if _is_safe(t_start, t_end):
            candidates.append(current)
        current += timedelta(hours=1)

    n_needed = len(incidents_df) * ratio
    if len(candidates) < n_needed:
        logger.warning(
            f"Seulement {len(candidates)} candidats négatifs disponibles "
            f"(besoin de {n_needed})"
        )
        n_needed = len(candidates)

    # Échantillonnage aléatoire reproductible
    rng = np.random.default_rng(42)
    chosen = rng.choice(candidates, size=n_needed, replace=False)

    rows = []
    for t_ref in chosen:
        t_start = t_ref - window
        t_end   = t_ref - exclude
        window_df = features_df[
            (features_df["snapshot_at"] >= t_start) &
            (features_df["snapshot_at"] <= t_end)
        ]
        if len(window_df) < 10:
            continue
        agg = _aggregate_window(window_df)
        agg["label"] = LABEL_NO_INCIDENT
        agg["incident_id"] = -1
        agg["incident_time"] = t_ref.isoformat()
        rows.append(agg)

    logger.info(f"  {len(rows)} exemples négatifs construits")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------

def train_and_evaluate(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    classes: List[str],
    feature_names: List[str],
) -> Dict[str, Any]:
    """
    Entraîne XGBoost ET Random Forest, compare les deux, retourne le meilleur.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, accuracy_score
    from sklearn.preprocessing import LabelEncoder

    try:
        from xgboost import XGBClassifier
        xgb_available = True
    except ImportError:
        logger.warning("XGBoost non installé — pip install xgboost. Seul Random Forest sera utilisé.")
        xgb_available = False

    le = LabelEncoder()
    le.fit(classes)
    y_train_enc = le.transform(y_train)
    y_test_enc  = le.transform(y_test)

    results = {}

    # --- Random Forest ---
    logger.info("Entraînement Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train_enc)
    rf_pred = rf.predict(X_test)
    rf_acc  = accuracy_score(y_test_enc, rf_pred)
    rf_report = classification_report(
        y_test_enc, rf_pred,
        target_names=le.classes_,
        output_dict=True,
        zero_division=0,
    )
    results["random_forest"] = {
        "model": rf,
        "accuracy": rf_acc,
        "report": rf_report,
    }
    logger.info(f"  Random Forest accuracy : {rf_acc:.3f}")

    # --- XGBoost ---
    if xgb_available:
        logger.info("Entraînement XGBoost...")
        n_classes = len(classes)
        xgb = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            objective="multi:softprob" if n_classes > 2 else "binary:logistic",
            num_class=n_classes if n_classes > 2 else None,
            random_state=42,
            n_jobs=-1,
        )
        xgb.fit(X_train, y_train_enc)
        xgb_pred = xgb.predict(X_test)
        xgb_acc  = accuracy_score(y_test_enc, xgb_pred)
        xgb_report = classification_report(
            y_test_enc, xgb_pred,
            target_names=le.classes_,
            output_dict=True,
            zero_division=0,
        )
        results["xgboost"] = {
            "model": xgb,
            "accuracy": xgb_acc,
            "report": xgb_report,
        }
        logger.info(f"  XGBoost accuracy     : {xgb_acc:.3f}")

    # --- Choisir le meilleur ---
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best      = results[best_name]
    logger.info(f"Meilleur modèle : {best_name} (accuracy={best['accuracy']:.3f})")

    # Feature importance (Random Forest toujours disponible)
    rf_model = results["random_forest"]["model"]
    importances = dict(zip(feature_names, rf_model.feature_importances_))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    logger.info("Top 10 features importantes (Random Forest) :")
    for feat, imp in top_features:
        logger.info(f"  {feat:35s} : {imp:.4f}")

    return {
        "best_model_name": best_name,
        "best_model":      best["model"],
        "best_accuracy":   best["accuracy"],
        "best_report":     best["report"],
        "label_encoder":   le,
        "feature_names":   feature_names,
        "all_results":     {k: {"accuracy": v["accuracy"], "report": v["report"]}
                            for k, v in results.items()},
        "top_features":    top_features,
    }


# ---------------------------------------------------------------------------
# Sauvegarde
# ---------------------------------------------------------------------------

def save_model(result: Dict[str, Any], classes: List[str]) -> Path:
    """Sauvegarde le modèle et ses métadonnées."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = MODEL_OUTPUT_DIR / f"predictive_{result['best_model_name']}_{timestamp}.pkl"
    meta_path  = MODEL_OUTPUT_DIR / f"predictive_{result['best_model_name']}_{timestamp}_meta.json"

    # Sauvegarder modèle + encodeur dans le même pkl
    bundle = {
        "model":         result["best_model"],
        "label_encoder": result["label_encoder"],
        "feature_names": result["feature_names"],
        "model_name":    result["best_model_name"],
        "trained_at":    datetime.now().isoformat(),
        "classes":       classes,
    }
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)

    # Métadonnées JSON lisibles
    meta = {
        "model_name":    result["best_model_name"],
        "trained_at":    datetime.now().isoformat(),
        "accuracy":      result["best_accuracy"],
        "classes":       classes,
        "feature_names": result["feature_names"],
        "top_features":  result["top_features"],
        "all_results":   {
            k: {"accuracy": v["accuracy"]}
            for k, v in result["all_results"].items()
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info(f"Modèle sauvegardé : {model_path}")
    logger.info(f"Métadonnées       : {meta_path}")
    return model_path


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def train(min_incidents: int = 50) -> Optional[Path]:
    """Pipeline complet d'entraînement. Retourne le chemin du modèle sauvegardé."""
    from sklearn.model_selection import train_test_split

    logger.info("=== DÉBUT ENTRAÎNEMENT MODÈLE PRÉDICTIF ===")

    # 1. Chargement
    features_df  = load_features_from_db()
    incidents_df = load_incidents_from_db(min_incidents=min_incidents)

    # 2. Construction dataset
    logger.info("Construction des exemples positifs...")
    positives = build_positive_examples(features_df, incidents_df)

    logger.info("Construction des exemples négatifs...")
    negatives = build_negative_examples(features_df, incidents_df, ratio=2)

    dataset = pd.concat([positives, negatives], ignore_index=True)
    logger.info(f"Dataset total : {len(dataset)} exemples")

    if len(dataset) < 20:
        logger.error("Dataset trop petit pour entraîner un modèle fiable.")
        return None

    # 3. Préparation
    X = dataset[FEATURE_COLUMNS].fillna(0).values
    y = dataset["label"].values
    classes = sorted(dataset["label"].unique().tolist())
    logger.info(f"Classes : {classes}")

    # Vérifier qu'on a au moins 2 exemples par classe
    for cls in classes:
        count = (y == cls).sum()
        if count < 2:
            logger.warning(f"Classe '{cls}' : seulement {count} exemple(s) — résultats peu fiables")

    # 4. Split train/test stratifié
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    logger.info(f"Train : {len(X_train)} | Test : {len(X_test)}")

    # 5. Entraînement
    result = train_and_evaluate(
        X_train, X_test, y_train, y_test,
        classes=classes,
        feature_names=FEATURE_COLUMNS,
    )

    # 6. Rapport final
    logger.info("\n=== RAPPORT DE PERFORMANCE ===")
    for model_name, model_result in result["all_results"].items():
        logger.info(f"\n{model_name.upper()} — accuracy : {model_result['accuracy']:.3f}")

    # 7. Sauvegarde
    model_path = save_model(result, classes)
    logger.info("\n=== ENTRAÎNEMENT TERMINÉ ===")
    return model_path


# ---------------------------------------------------------------------------
# Point d'entrée CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne le modèle prédictif de pannes RG250")
    parser.add_argument(
        "--min-incidents", type=int, default=50,
        help="Nombre minimum d'incidents confirmés requis (défaut: 50)"
    )
    args = parser.parse_args()
    train(min_incidents=args.min_incidents)
