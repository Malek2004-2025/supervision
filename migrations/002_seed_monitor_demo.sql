-- Seed de démonstration pour monitor.html
-- Objectif:
--   1) remplir t_predictions avec 4 alertes prédictives réalistes pour RG250
--   2) remplir hitl_unknown_states avec 2 états OOD cohérents
--
-- Remarque:
--   Les scores Mahalanobis / Isolation Forest affichés par monitor.html
--   proviennent du cache mémoire runtime de l'OOD Guard. Les lignes insérées
--   ici permettent d'afficher les états OOD, mais pas de forcer ces scores
--   sans détection réelle à l'exécution.

SET NOCOUNT ON;

DECLARE @now DATETIME2 = SYSDATETIME();
DECLARE @base_predictions DATETIME2 = DATEADD(MINUTE, -30, @now);
DECLARE @base_ood DATETIME2 = DATEADD(MINUTE, -12, @now);

/* ========================================================================
   t_predictions
   ======================================================================== */

;WITH demo_predictions AS (
    SELECT
        'RG250' AS machine_id,
        DATEADD(MINUTE, 0,  @base_predictions) AS [timestamp],
        'derive_thermique_fond' AS scenario_nom,
        'soudure_fond' AS module,
        'Chaufferette Bottom1 L1' AS composant,
        'Dérive thermique fond' AS panne_cible,
        'Niv1' AS niveau,
        'WARNING' AS severite,
        CAST(88.4 AS FLOAT) AS valeur_actuelle,
        CAST(92.0 AS FLOAT) AS valeur_normale,
        CAST(-0.42 AS FLOAT) AS tendance,
        CAST(18.0 AS FLOAT) AS temps_restant_min,
        'Baisse progressive de la température fond: PID élevé, marge avant seuil critique réduite.' AS message,
        'NUIT' AS shift,
        'Dérive thermique fond détectée sur la zone basse de soudure.' AS dedupe_key
    UNION ALL
    SELECT
        'RG250',
        DATEADD(MINUTE, 5, @base_predictions),
        'pid_anormal_sommet',
        'soudure_sommet',
        'PID Sommet Loop 2',
        'PID anormal sommet',
        'Niv3',
        'CRITICAL',
        CAST(96.8 AS FLOAT),
        CAST(84.0 AS FLOAT),
        CAST(4.95 AS FLOAT),
        CAST(7.0 AS FLOAT),
        'Oscillation PID au-dessus du seuil critique sur le sommet, dérive persistante depuis plusieurs cycles.' AS message,
        'NUIT',
        'PID anormal sommet critique'
    UNION ALL
    SELECT
        'RG250',
        DATEADD(MINUTE, 12, @base_predictions),
        'niveau_produit_cuve',
        'dosage',
        'Cuve produit principale',
        'Niveau bas cuve produit',
        'Niv3',
        'WARNING',
        CAST(19.6 AS FLOAT),
        CAST(20.0 AS FLOAT),
        CAST(-1.10 AS FLOAT),
        CAST(14.0 AS FLOAT),
        'Niveau cuve en baisse régulière, planification de réapprovisionnement recommandée avant alarme critique.' AS message,
        'NUIT',
        'Niveau bas cuve produit'
    UNION ALL
    SELECT
        'RG250',
        DATEADD(MINUTE, 20, @base_predictions),
        'derive_flowmetre',
        'dosage',
        'Débitmètre ligne 1',
        'Dérive débitmètre',
        'Niv1',
        'CRITICAL',
        CAST(1.37 AS FLOAT),
        CAST(1.00 AS FLOAT),
        CAST(0.68 AS FLOAT),
        CAST(6.0 AS FLOAT),
        'Dérive débitmètre sévère sur la ligne de dosage, écart durable par rapport au nominal.' AS message,
        'NUIT',
        'Dérive débitmètre ligne 1'
)
INSERT INTO t_predictions (
    machine_id,
    [timestamp],
    scenario_nom,
    module,
    composant,
    panne_cible,
    niveau,
    severite,
    valeur_actuelle,
    valeur_normale,
    tendance,
    temps_restant_min,
    message,
    shift,
    created_at
)
SELECT
    p.machine_id,
    p.[timestamp],
    p.scenario_nom,
    p.module,
    p.composant,
    p.panne_cible,
    p.niveau,
    p.severite,
    p.valeur_actuelle,
    p.valeur_normale,
    p.tendance,
    p.temps_restant_min,
    p.message,
    p.shift,
    DATEADD(SECOND, 2, p.[timestamp])
FROM demo_predictions p
WHERE NOT EXISTS (
    SELECT 1
    FROM t_predictions t
    WHERE t.machine_id = p.machine_id
      AND t.scenario_nom = p.scenario_nom
      AND t.message = p.message
);

/* ========================================================================
   hitl_unknown_states
   ======================================================================== */

;WITH demo_ood AS (
    SELECT
        DATEADD(MINUTE, 0, @base_ood) AS [timestamp],
        'SUSPECT' AS detection_reason,
        'Etat OOD probable: dérive thermique sur stérilisation, vitesse encore stable mais écart capteurs croissant.' AS message,
        CAST(0.92 AS FLOAT) AS current_speed_ratio,
        CAST(7.0 AS FLOAT) AS occurrences_last_1h,
        CAST(2 AS INT) AS active_alarms_count,
        CAST(61.3 AS FLOAT) AS tank_level,
        CAST(0 AS INT) AS minutes_in_current_stop,
        CAST(1.8 AS FLOAT) AS reject_rate,
        CAST(4.2 AS FLOAT) AS temp_top_deviation,
        CAST(3.7 AS FLOAT) AS temp_bottom_deviation,
        CAST(91.5 AS FLOAT) AS temp_steril_max,
        CAST(-0.12 AS FLOAT) AS speed_trend_15min,
        CAST(175 AS INT) AS event_code,
        CAST(3 AS INT) AS machine_state,
        CAST(1 AS BIT) AS critical_alarm_active,
        CAST(0 AS BIT) AS cip_active,
        CAST(1 AS BIT) AS sterilization_active,
        'Etat OOD suspect stérilisation' AS dedupe_key
    UNION ALL
    SELECT
        DATEADD(MINUTE, 7, @base_ood),
        'UNKNOWN',
        'Etat OOD inconnu: ralentissement machine, alarme critique active et plusieurs écarts simultanés sur le process.' AS message,
        CAST(0.74 AS FLOAT),
        CAST(11.0 AS FLOAT),
        CAST(4 AS INT),
        CAST(54.8 AS FLOAT),
        CAST(18 AS INT),
        CAST(4.6 AS FLOAT),
        CAST(0.0 AS FLOAT),
        CAST(0.0 AS FLOAT),
        CAST(78.2 AS FLOAT),
        CAST(-0.28 AS FLOAT),
        CAST(102 AS INT),
        CAST(2 AS INT),
        CAST(1 AS BIT),
        CAST(0 AS BIT),
        CAST(0 AS BIT),
        'Etat OOD inconnu ralenti'
)
INSERT INTO hitl_unknown_states (
    [timestamp],
    detection_reason,
    message,
    current_speed_ratio,
    occurrences_last_1h,
    active_alarms_count,
    tank_level,
    minutes_in_current_stop,
    reject_rate,
    temp_top_deviation,
    temp_bottom_deviation,
    temp_steril_max,
    speed_trend_15min,
    event_code,
    machine_state,
    critical_alarm_active,
    cip_active,
    sterilization_active
)
SELECT
    o.[timestamp],
    o.detection_reason,
    o.message,
    o.current_speed_ratio,
    o.occurrences_last_1h,
    o.active_alarms_count,
    o.tank_level,
    o.minutes_in_current_stop,
    o.reject_rate,
    o.temp_top_deviation,
    o.temp_bottom_deviation,
    o.temp_steril_max,
    o.speed_trend_15min,
    o.event_code,
    o.machine_state,
    o.critical_alarm_active,
    o.cip_active,
    o.sterilization_active
FROM demo_ood o
WHERE NOT EXISTS (
    SELECT 1
    FROM hitl_unknown_states h
    WHERE h.detection_reason = o.detection_reason
      AND h.message = o.message
);

PRINT 'Seed monitor démonstration appliqué avec succès.';
