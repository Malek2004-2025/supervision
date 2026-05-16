"""
app.core.config.py
Schéma de configuration centralisée - Paramètres application.

Rôle:
    Définit le schéma Pydantic et charge les paramètres depuis
    variables d'environnement (.env). Source unique de vérité.

Fonctionnalités principales:
    - Validation types variables via Pydantic
    - Chargement .env automatique
    - Valeurs defaults raisonnables
    - Documentation inline param
    - Support override runtime
"""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ============================================================================
    # CONFIGURATION EXISTANTE (INCHANGÉE)
    # ============================================================================
    
    PME_FILE_PATH: str = "data/pme_output.txt"
    OFFSET_FILE_PATH: str = "data/offset.json"
    BOOL_READ_INTERVAL: int = 1
    INT_READ_INTERVAL: int = 10
    BUFFER_MAX_SIZE: int = 500
    LOG_FILE_PATH: str = "app/core/logs/acquisition.log"
    FILE_RETRY_DELAY: int = 5
    
    DB_SERVER: str = "localhost"
    DB_NAME: str = "supervision_rg250"
    DB_USER: str = ""
    DB_PASSWORD: str = ""
    DB_DRIVER: str = "ODBC Driver 17 for SQL Server"
    
    # Validation (Étape 3A)
    VALIDATION_LOG_PATH: str = "app/core/logs/validation.log"
    NOISE_LOG_PATH: str = "app/core/logs/noise_events.log"
    LOG_THROTTLE_MAX_PER_MINUTE: int = 10
    OVERFLOW_MAX_SIZE: int = 5000    # BUFFER_MAX_SIZE * 10
    LOG_CYCLE_INTERVAL: int = 100    # Log tous les 100 cycles
    # ============================================================================
    # CONFIGURATION FEATURES ML (NOUVEAU — ÉTAPE 3B)
    # ============================================================================
    
    # --- Features logs ---
    FEATURES_LOG_PATH: str = "app/core/logs/features.log"
    
    # ============================================================================
    # CONFIGURATION ML (NOUVEAU — ÉTAPE 3C)
    # ============================================================================

    # --- Modèle ML ---
    ML_MODEL_PATH: str = "models/random_forest_classifier.pkl" # Chemin du modèle pré-entraîné
    ML_MODEL_ENABLED: bool = True  # Activer/désactiver ML

    # --- Radar d'anticipation (XGBoost, snapshot global features_cache) ---
    RADAR_XGB_ENABLED: bool = False
    RADAR_XGB_MODEL_PATH: str = "models/xgboost_radar.pkl"
    RADAR_INTERVAL_SECONDS: int = 60
    RADAR_MIN_PROBA: float = 0.60
    RADAR_MACHINE_ID: str = "RG250"
    # Fenêtre (minutes) : alerte module récente dans t_predictions → pas d'email anticipation
    RADAR_SUPPRESS_WINDOW_MINUTES: int = 30

    # ============================================================================
    # CONFIGURATION SEUILS PRÉDICTIFS (VALIDATION ML)
    # ============================================================================
    
    # --- Seuils pour validation par XGBoost ---
    # Lorsqu'un scénario détecte une anomalie, le modèle XGBoost valide.
    # Ces seuils définissent le comportement de la validation.
    
    # Confiance minimale pour accepter la prédiction du modèle (0.0 à 1.0)
    # Si confidence_score < seuil: garder label_scenario
    # Si confidence_score >= seuil: utiliser label_ml
    ML_CONFIDENCE_THRESHOLD: float = 0.70
    
    # Seuil de probabilité de normalité pour rejeter une alerte
    # Si score_normal >= seuil: bloquer l'alerte (considérée comme fausse)
    ML_SCORE_NORMAL_THRESHOLD: float = 0.40
    
    # Confiance minimale pour les détections indépendantes (sans scénario)
    # Le modèle ML indépendant doit avoir au minimum cette confiance pour déclencher une alerte
    ML_INDEPENDENT_CONFIDENCE_THRESHOLD: float = 0.60

    # Les hyperparamètres ML et seuils métier sont désormais dans app.core.constants

    # ============================================================================
    # CONFIGURATION SMTP (NOUVEAU — NOTIFICATIONS)
    # ============================================================================

    SMTP_SERVER: str = ""
    SMTP_PORT: int = 587
    SMTP_SENDER: str = ""
    SMTP_PASSWORD: str = ""
    EMAIL_SUPERVISEUR: str = ""
    SMTP_USE_TLS: bool = False
    OEE_ALERT_THRESHOLD: float = 0.70
    # GROQ (LLM provider) configuration
    # Set `GROQ_API_URL` and `GROQ_MODEL` here so all modules use the
    # same configuration and can be updated from a single source.
    GROQ_API_URL: str = "https://api.groq.com/openai/v1/chat/completions"
    # Default model value kept for backwards compatibility; replace with a
    # supported model for your account in .env if needed (recommended).
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_API_KEY: str = ""

    @field_validator(
        "SMTP_SERVER",
        "SMTP_SENDER",
        "SMTP_PASSWORD",
        "EMAIL_SUPERVISEUR",
        mode="before",
    )
    @classmethod
    def _strip_smtp_text(cls, value):
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip().strip('"').strip("'")
        return value

    @field_validator("SMTP_USE_TLS", mode="before")
    @classmethod
    def _normalize_smtp_use_tls(cls, value):
        if isinstance(value, str):
            cleaned = value.split("#", 1)[0].strip().lower()
            if cleaned in {"1", "true", "yes", "on"}:
                return True
            if cleaned in {"0", "false", "no", "off"}:
                return False
        return value

settings = Settings()