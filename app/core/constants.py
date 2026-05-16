#app/core/constants.py
TYPE_RANGES: dict = {
    'BOOL': (0, 1),
    'INT': (-32768, 32767),
    'DINT': (0, 2147483647),
    'WORD': (0, 65535),
    'LREAL': (float('-inf'), float('inf')),
}

KNOWN_MACHINES: list = ["RG250"]

MAX_SPEED: int = 5600
TIMESTAMP_FUTURE_TOLERANCE_MINUTES: int = 5
TIMESTAMP_MAX_AGE_DAYS: int = 30
DUPLICATE_WINDOW_MINUTES: int = 5
FLIPFLOP_MAX_CHANGES: int = 5
FLIPFLOP_WINDOW_SECONDS: int = 10

CACHE_MAX_SIZE: int = 1000
CACHE_TTL_SECONDS: int = 10
PREFETCH_ENABLED: bool = True
PREFETCH_INTERVAL_SECONDS: int = 5

SPEED_HISTORY_WINDOW_MINUTES: int = 15
SPEED_HISTORY_MAX_POINTS: int = 900
OCCURRENCE_WINDOW_HOURS: int = 1

RF_N_ESTIMATORS: int = 100
RF_MAX_DEPTH: int = 15
RF_MAX_FEATURES: str = "sqrt"
RF_MIN_SAMPLES_SPLIT: int = 10
RF_MIN_SAMPLES_LEAF: int = 5
RF_CLASS_WEIGHT: str = "balanced"
RF_RANDOM_STATE: int = 42

ML_MIN_CONFIDENCE: float = 0.5
ML_HIGH_CONFIDENCE: float = 0.9
ML_USE_DEFAULT_ON_LOW_CONFIDENCE: bool = True

# --- Tags ML requis (35 tags critiques) ---
ML_REQUIRED_TAGS: list = [
    # État machine (5 tags)
    'M00175', 'M02102', 'M02105', 'M00554', 'M02104',
    # Vitesse (1 tag)
    'R00303',
    # Températures réelles (9 tags)
    'R00360', 'R00361', 'R00362', 'R00363',
    'R00260', 'R00261', 'R00262', 'R00263',
    # Températures consignes (9 tags)
    'R00364', 'R00365', 'R08196', 'R08200',
    'R00264', 'R00265', 'R00266', 'R00267',
    # Compteurs production (4 tags)
    'R01498', 'R01490', 'R01500', 'R01492',
    # Niveau tank (1 tag)
    'R01018',
    # Alarme critique (1 tag)
    'M00827',
    # Stérilisation (1 tag)
    'M01239',
    
]

# --- Machine state priority ---
STATE_PRIORITY: dict = {
    'STATE_ALARM': 1,
    'STATE_CIP': 2,
    'STATE_SETUP': 3,
    'STATE_RUN': 4,
    'STATE_STOP': 5,
}

# --- Feature defaults (si tag absent) ---
FEATURE_DEFAULTS: dict = {
    'event_code': 0,
    'machine_state': 'STATE_UNKNOWN',
    'current_speed_ratio': 0.0,
    'occurrences_last_1h': 0,
    'critical_alarm_active': 0,
    'active_alarms_count': 0,
    'tank_level': 0,
    'minutes_in_current_stop': 0,
    'reject_rate': 0.0,
    'cip_active': 0,
    'temp_top_deviation': 0.0,
    'temp_bottom_deviation': 0.0,
    'temp_steril_max': 0.0,
    'sterilization_active': 0,
    'speed_trend_15min': 0.0,
}

ALARM_RETENTION_HOURS: int = 24

SHIFT_RANGES: dict = {
    "MATIN": (6, 14),
    "SOIR": (14, 22),
    "NUIT": (22, 6),
}

# --- Predictive: Doser drift ---
DOSER_DRIFT_LINE_TAGS: dict = {
    "L1": "R02355",
    "L2": "R02455",
}
DOSER_DRIFT_RUN_TAG: str = "M00175"
DOSER_DRIFT_WEIGHT_CONTROL_TAG: str = "M00703"
DOSER_DRIFT_SPEED_TAG: str = "R00303"

DOSER_DRIFT_MIN_SPEED_RATIO: float = 0.60
DOSER_DRIFT_SAMPLE_INTERVAL_SECONDS: int = 30
DOSER_DRIFT_HISTORY_WINDOW_HOURS: int = 4
DOSER_DRIFT_FAST_WINDOW_MINUTES: int = 30
DOSER_DRIFT_SLOW_WINDOW_HOURS: int = 4

DOSER_DRIFT_ABS_INFO_THRESHOLD: float = 25.0
DOSER_DRIFT_ABS_WARNING_THRESHOLD: float = 40.0
DOSER_DRIFT_ABS_CRITICAL_THRESHOLD: float = 65.0

DOSER_DRIFT_SLOPE_WARNING_PER_HOUR: float = 8.0
DOSER_DRIFT_SLOPE_CRITICAL_PER_HOUR: float = 15.0
DOSER_DRIFT_SUSTAIN_WARNING_MINUTES: int = 45
DOSER_DRIFT_SUSTAIN_CRITICAL_MINUTES: int = 30

DOSER_DRIFT_SPAM_DELAY_MINUTES: int = 25
DOSER_DRIFT_FAILURE_LIMIT: float = 80.0

# --- Predictive: Dosing quality (S2) ---
DOSING_QUALITY_RUN_TAG: str = "M00175"
DOSING_QUALITY_WEIGHT_CONTROL_TAG: str = "M00703"
DOSING_QUALITY_SPEED_TAG: str = "R00303"

DOSING_QUALITY_WEIGHT_ERROR_TAGS: dict = {
    "L1": "R02353",
    "L2": "R02453",
}

DOSING_QUALITY_CORRECTION_TAGS: dict = {
    "L1": "R02355",
    "L2": "R02455",
}

DOSING_QUALITY_NOT_OK_TAGS: dict = {
    "L1": "R01490",
    "L2": "R01492",
}

DOSING_QUALITY_OK_TAGS: dict = {
    "L1": "R01498",
    "L2": "R01500",
}

DOSING_QUALITY_EVAL_INTERVAL_SECONDS: int = 20
DOSING_QUALITY_ANTI_SPAM_MINUTES: int = 20
DOSING_QUALITY_STARTUP_IGNORE_MINUTES: int = 5

DOSING_QUALITY_SLOPE_WINDOW_MINUTES: int = 10
DOSING_QUALITY_ZSCORE_WINDOW_MINUTES: int = 12
DOSING_QUALITY_HISTORY_MAX_POINTS: int = 72

DOSING_QUALITY_WEIGHT_NORMAL_G: float = 10.0
DOSING_QUALITY_WEIGHT_WARNING_G: float = 16.0
DOSING_QUALITY_WEIGHT_CRITICAL_G: float = 26.0

DOSING_QUALITY_ZSCORE_WARNING: float = 2.5
DOSING_QUALITY_ZSCORE_CRITICAL: float = 3.5

DOSING_QUALITY_REJECT_WARNING: float = 0.06
DOSING_QUALITY_REJECT_CRITICAL: float = 0.12

DOSING_QUALITY_SLOPE_WARNING_PER_HOUR: float = 4.0
DOSING_QUALITY_SLOPE_CRITICAL_PER_HOUR: float = 8.0



# ─────────────────────────────────────────────
#  S3 — Thermal drift detection — constants
# ─────────────────────────────────────────────

# Module identity
THERMAL_DRIFT_MODULE_ID: str = "S3_ThermalDrift"
THERMAL_DRIFT_SUBSYSTEM: str = "heating"
THERMAL_DRIFT_ANOMALY_TYPE: str = "thermal_drift"

# ── PLC condition tags ──────────────────────
THERMAL_DRIFT_PRODUCTION_TAG: str = "M00175"   # 1 = machine en production
THERMAL_DRIFT_HEATERS_TAG: str = "M00201"      # 1 = heaters activés
THERMAL_DRIFT_PREHEAT_TAG: str = "M00201"      # réutilisé : ignoré si pas encore stable

# Durée minimale depuis démarrage avant analyse (minutes)
THERMAL_DRIFT_WARMUP_MINUTES: int = 15

# ── Zone definitions ────────────────────────
# Chaque zone : (tag_temp, tag_setpoint, tag_pid)
THERMAL_DRIFT_ZONES: dict = {
    "STERIL_L1": {
        "temp":     "R00362",
        "setpoint": "R00366",
        "pid":      "R00310",
        "alarms":   ["M00332", "M00342", "M00362"],
    },
    "STERIL_L2": {
        "temp":     "R00363",
        "setpoint": "R00367",
        "pid":      "R00311",
        "alarms":   ["M00333", "M00343", "M00363"],
    },
    "TOP_L1": {
        "temp":     "R00360",
        "setpoint": "R00364",
        "pid":      "R00308",
        "alarms":   ["M00330", "M00340", "M00360"],
    },
    "TOP_L2": {
        "temp":     "R00361",
        "setpoint": "R00365",
        "pid":      "R00309",
        "alarms":   ["M00331", "M00341", "M00361"],
    },
    "BOTTOM_1_L1": {
        "temp":     "R00260",
        "setpoint": "R00264",
        "pid":      "R00208",
        "alarms":   ["M00230", "M00240", "M00260"],
    },
    "BOTTOM_1_L2": {
        "temp":     "R00261",
        "setpoint": "R00265",
        "pid":      "R00209",
        "alarms":   ["M00231", "M00241", "M00261"],
    },
    "BOTTOM_2_L1": {
        "temp":     "R00262",
        "setpoint": "R00266",
        "pid":      "R00210",
        "alarms":   ["M00232", "M00242", "M00262"],
    },
    "BOTTOM_2_L2": {
        "temp":     "R00263",
        "setpoint": "R00267",
        "pid":      "R00211",
        "alarms":   ["M00233", "M00243", "M00263"],
    },
}

# ── History windows ─────────────────────────
THERMAL_DRIFT_TEMP_HISTORY_WINDOW_MINUTES: int = 45   # fenêtre max conservation temp
THERMAL_DRIFT_PID_HISTORY_WINDOW_MINUTES: int = 30    # fenêtre max conservation PID
THERMAL_DRIFT_SLOPE_WINDOW_MINUTES: int = 30           # fenêtre calcul pente
THERMAL_DRIFT_ZSCORE_WINDOW_MINUTES: int = 120         # fenêtre Z-score (2 h)

THERMAL_DRIFT_MIN_HISTORY_POINTS: int = 15            # minimum points avant analyse

# ── PLC alarm limit ─────────────────────────
THERMAL_DRIFT_PLC_ALARM_LIMIT_C: float = 10.0         # ±10 °C → alarme PLC

# ── Slope thresholds (°C/min, négatif = refroidissement) ───
THERMAL_DRIFT_SLOPE_WARNING_C_PER_MIN: float = -0.35
THERMAL_DRIFT_SLOPE_CRITICAL_C_PER_MIN: float = -0.70

# ── PID saturation thresholds (%) ───────────
THERMAL_DRIFT_PID_WARNING_PCT: float = 85.0
THERMAL_DRIFT_PID_CRITICAL_PCT: float = 93.0
THERMAL_DRIFT_PID_AVG_POINTS: int = 12    # nb mesures récentes pour la moyenne PID

# ── Time-to-alarm thresholds (minutes) ──────
THERMAL_DRIFT_TIME_ALARM_WARNING_MIN: float = 25.0    # < 25 min → Warning
THERMAL_DRIFT_TIME_ALARM_CRITICAL_MIN: float = 12.0   # < 12 min → Critical

# ── Z-score thresholds ───────────────────────
THERMAL_DRIFT_ZSCORE_WARNING: float = -2.5
THERMAL_DRIFT_ZSCORE_CRITICAL: float = -3.2

# ── Anti-spam ────────────────────────────────
THERMAL_DRIFT_ANTISPAM_MINUTES: int = 20  # une alerte max par zone par 20 min

# ── Engine timing ────────────────────────────
THERMAL_DRIFT_ANALYSIS_INTERVAL_SECONDS: int = 30

# --- Predictive: PID behavior anomaly (S4) ---
PID_ANOMALY_MODULE_ID: str = "S4"
PID_ANOMALY_SUBSYSTEM: str = "HEATING"
PID_ANOMALY_ANOMALY_TYPE: str = "PID_BEHAVIOR_ANOMALY"

PID_ANOMALY_ANALYSIS_INTERVAL_SECONDS: int = 30
PID_ANOMALY_TEMP_TOLERANCE_C: float = 8.0
PID_ANOMALY_LEARNING_WINDOW_HOURS: int = 48
PID_ANOMALY_CONFIRMATION_WINDOW_MINUTES: int = 20
PID_ANOMALY_ZSCORE_WARNING: float = 2.0
PID_ANOMALY_ZSCORE_CRITICAL: float = 3.0
PID_ANOMALY_MIN_STATS_WINDOW_SIZE: int = 30

PID_ANOMALY_PRODUCTION_TAG: str = "M00175"
PID_ANOMALY_PREHEAT_TAG: str = "M00200"

PID_ANOMALY_ZONES: dict = {
    "Z1": {"pid": "R00208", "temp": "R00260", "setpoint": "R00264"},
    "Z2": {"pid": "R00209", "temp": "R00261", "setpoint": "R00265"},
    "Z3": {"pid": "R00210", "temp": "R00262", "setpoint": "R00266"},
    "Z4": {"pid": "R00211", "temp": "R00263", "setpoint": "R00267"},
    "Z5": {"pid": "R00308", "temp": "R00360", "setpoint": "R00364"},
    "Z6": {"pid": "R00309", "temp": "R00361", "setpoint": "R00365"},
    "Z7": {"pid": "R00310", "temp": "R00362", "setpoint": "R00366"},
    "Z8": {"pid": "R00311", "temp": "R00363", "setpoint": "R00367"},
}

# --- Predictive: Tank low level remaining time (S5) ---
TANK_LOW_TIME_MODULE_ID: str = "S5"
TANK_LOW_TIME_SUBSYSTEM: str = "DOSING"
TANK_LOW_TIME_ANOMALY_TYPE: str = "TANK_LOW_TIME_REMAINING"

TANK_LOW_TIME_ANALYSIS_INTERVAL_SECONDS: int = 30
TANK_LOW_TIME_CAPACITY_LITERS: float = 1000.0
TANK_LOW_TIME_DEFAULT_ALARM_LOW_LEVEL_PERCENT: float = 20.0
TANK_LOW_TIME_HISTORY_WINDOW_MINUTES: int = 10
TANK_LOW_TIME_MIN_CONSUMPTION_PER_MIN: float = 0.5
TANK_LOW_TIME_ANTI_SPAM_MINUTES: int = 5
TANK_LOW_TIME_WARNING_MINUTES: float = 20.0
TANK_LOW_TIME_CRITICAL_MINUTES: float = 8.0
TANK_LOW_TIME_MAX_MINUTES: float = 180.0
TANK_LOW_TIME_MACHINE_STOP_LONG_MINUTES: int = 15
TANK_LOW_TIME_MIN_HISTORY_POINTS: int = 3

TANK_LOW_TIME_LEVEL_TAG: str = "R01012"
TANK_LOW_TIME_ALARM_THRESHOLD_TAG: str = "R01016"
TANK_LOW_TIME_DOSER_TAGS: list = ["R00470", "R00471", "R00475", "R00476"]
TANK_LOW_TIME_ALARM_ACTIVE_TAG: str = "M01108"
TANK_LOW_TIME_ALARM_LOW_LEVEL_TAG: str = "M01107"
TANK_LOW_TIME_PROBE_ACTIVE_TAG: str = "M01802"
TANK_LOW_TIME_PRODUCTION_TAG: str = "M00175"

# --- Predictive: Lower rail drift (S9) ---
RAIL_DRIFT_MODULE_ID: str = "S9"
RAIL_DRIFT_SUBSYSTEM: str = "MECHANICAL"
RAIL_DRIFT_ANOMALY_TYPE: str = "LOWER_RAIL_DRIFT"

RAIL_DRIFT_HISTORY_WINDOW_MINUTES: int = 120
RAIL_DRIFT_MIN_POINTS: int = 40
RAIL_DRIFT_SLOPE_NOISE_MM_PER_MIN: float = 0.008
RAIL_DRIFT_R2_MIN: float = 0.65
RAIL_DRIFT_MAX_PREDICTION_MINUTES: float = 120.0
RAIL_DRIFT_MIN_PREDICTION_MINUTES: float = 5.0
RAIL_DRIFT_WARNING_MINUTES: float = 120.0
RAIL_DRIFT_CRITICAL_MINUTES: float = 20.0
RAIL_DRIFT_ANALYSIS_INTERVAL_SECONDS: int = 60
RAIL_DRIFT_ANTI_SPAM_MINUTES: int = 5

RAIL_DRIFT_POSITION_TAG: str = "R08160"
RAIL_DRIFT_SETPOINT_TAG: str = "R00720"
RAIL_DRIFT_LIMIT_LOW_TAG: str = "R00148"
RAIL_DRIFT_LIMIT_HIGH_TAG: str = "R00150"

RAIL_DRIFT_PRODUCTION_TAG: str = "M00175"
RAIL_DRIFT_CIP_TAG: str = "M01504"
RAIL_DRIFT_ACTIVE_ALARM_TAG: str = "M00764"

# ─────────────────────────────────────────────
#  S8 — Sonotrode wear detection
# ─────────────────────────────────────────────

# Module identity
SONOTRODE_WEAR_MODULE_ID: str = "S8"
SONOTRODE_WEAR_SUBSYSTEM: str = "WELDING"
SONOTRODE_WEAR_ANOMALY_TYPE: str = "SONOTRODE_WEAR"

# PLC condition tags
SONOTRODE_WEAR_PRODUCTION_TAG: str = "M00175"
SONOTRODE_WEAR_CIP_TAG: str = "M01504"
SONOTRODE_WEAR_STERIL_TAG: str = "M01239"

# Welding active tags (read energy only when welding)
SONOTRODE_WEAR_WELD_ACTIVE_TAGS: dict = {
    "L1": "M04006",
    "L2": "M04016",
}

# Energy tags (primary signal)
SONOTRODE_WEAR_ENERGY_TAGS: dict = {
    "L1": "R04919",
    "L2": "R04969",
}

# Power level tags (for compensation context)
SONOTRODE_WEAR_POWER_TAGS: dict = {
    "L1": "R04931",
    "L2": "R04981",
}

# Timing
SONOTRODE_WEAR_ANALYSIS_INTERVAL_SECONDS: int = 30

# Learning buffer: subsampled to preserve memory
# 48h @ 1pt/30s = 5760 pts/line — too much
# Strategy: store every sample (welding is not continuous),
# but cap at 48h with max_points safety net
SONOTRODE_WEAR_LEARNING_WINDOW_HOURS: float = 48.0
SONOTRODE_WEAR_LEARNING_MAX_POINTS: int = 6000   # ~48h if welding ~2min/cycle
SONOTRODE_WEAR_MIN_LEARNING_POINTS: int = 500    # minimum before analysis starts

# Confirmation window: smooth over 20 min to avoid spikes
SONOTRODE_WEAR_CONFIRMATION_WINDOW_MINUTES: int = 20
SONOTRODE_WEAR_CONFIRMATION_MAX_POINTS: int = 50

# Z-score thresholds
SONOTRODE_WEAR_ZSCORE_WARNING: float = 3.0
SONOTRODE_WEAR_ZSCORE_CRITICAL: float = 5.0

# Anti-spam
SONOTRODE_WEAR_ANTI_SPAM_MINUTES: int = 30