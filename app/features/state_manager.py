"""
Gestionnaire d'états - Suivi transitions et durées.

Rôle:
    Suit les transitions d'état pour chaque tag et calcule les durées
    de séjour. Base pour features temporelles ML.

Fonctionnalités principales:
    - Machine d'état simplifiée par tag
    - Détection transitions (timestamp entrée/sortie)
    - Calcul durées séjour (pour features temporelles)
    - Historique limité transitions (derniers N)
    - Stabilité d'état (seuil changements min avant validation)

Points d'implémentation clés:
    - Machine State indépendante depuis 5 tags BOOL avec priorité
    - STATE_UNKNOWN quand tous les tags sont absents du cache
    - Démarrage à froid : _stop_start_time initialisé si machine déjà en STOP
    - get_stop_duration_minutes() sans effet de bord (lecture pure)
    - Toute la logique de transition dans 
    
"""

import logging
from datetime import datetime
from typing import Optional

from app.features.cache_manager import cache_manager

logger = logging.getLogger(__name__)

# Tags état machine
_STATE_TAGS = ['M00175', 'M02102', 'M02105', 'M00554', 'M02104']


class StateManager:
    """
    Gère état machine et transitions.
    """

    def __init__(self):
        self._current_state: Optional[str] = None
        self._previous_state: Optional[str] = None
        self._stop_start_time: Optional[datetime] = None
        self._transitions_count = 0

    def get_current_state(self) -> str:
        """
        Résout état machine depuis 5 tags BOOL.
        Priorité : ALARM > CIP > SETUP > RUN > STOP > UNKNOWN

        Returns:
            État résolu parmi :
            STATE_ALARM, STATE_CIP, STATE_SETUP, STATE_RUN,
            STATE_STOP, STATE_UNKNOWN
        """
        # Lire 5 tags depuis cache — None si absent
        state_run   = cache_manager.get('M00175')
        state_stop  = cache_manager.get('M02102')
        state_setup = cache_manager.get('M02105')
        state_cip   = cache_manager.get('M00554')
        state_alarm = cache_manager.get('M02104')

        # Finding 3 — si tous les tags sont absents → état inconnu
        # Évite un faux STATE_STOP quand le cache est vide au démarrage
        all_absent = all(
            v is None
            for v in [state_run, state_stop, state_setup, state_cip, state_alarm]
        )
        if all_absent:
            logger.warning(
                "[STATE] Tous les tags état absents du cache — STATE_UNKNOWN"
            )
            resolved_state = 'STATE_UNKNOWN'
        else:
            # Fallback 0 uniquement après vérification all_absent
            state_run   = state_run   or 0
            state_stop  = state_stop  or 0
            state_setup = state_setup or 0
            state_cip   = state_cip   or 0
            state_alarm = state_alarm or 0

            # Résolution par priorité
            if state_alarm == 1:
                resolved_state = 'STATE_ALARM'
            elif state_cip == 1:
                resolved_state = 'STATE_CIP'
            elif state_setup == 1:
                resolved_state = 'STATE_SETUP'
            elif state_run == 1:
                resolved_state = 'STATE_RUN'
            else:
                resolved_state = 'STATE_STOP'

        # ─── Détection transition ────────────────────────────────────
        if self._current_state is not None and self._current_state != resolved_state:
            self._transitions_count += 1
            logger.info(
                f"[STATE TRANSITION] {self._current_state} → {resolved_state}"
            )

            # Transition anormale RUN → ALARM sans phase STOP
            if (
                self._current_state == 'STATE_RUN'
                and resolved_state == 'STATE_ALARM'
                and (state_stop == 0 if not all_absent else True)
            ):
                logger.warning(
                    "[ABNORMAL TRANSITION] RUN → ALARM without STOP phase"
                )

        # ─── Gestion _stop_start_time (centralisée ici) ──────────────
        # Toute la logique de timer est dans get_current_state()
        # get_stop_duration_minutes() est une lecture pure

        if resolved_state == 'STATE_STOP':
            if self._current_state != 'STATE_STOP':
                # Transition vers STOP — démarrer le timer
                self._stop_start_time = datetime.now()
                logger.debug("[STATE] Début arrêt détecté — timer démarré")

            elif self._current_state is None:
                # Finding 2 — démarrage à froid, machine déjà en STOP
                # On sait qu'elle est arrêtée maintenant, pas depuis combien de temps
                self._stop_start_time = datetime.now()
                logger.info(
                    "[STATE] Démarrage à froid — machine déjà en STOP, "
                    "timer initialisé à now()"
                )

        elif self._stop_start_time is not None:
            # Machine quitte STOP → reset timer
            self._stop_start_time = None
            logger.debug("[STATE] Fin arrêt — timer reset")

        # ─── Mise à jour états ───────────────────────────────────────
        self._previous_state = self._current_state
        self._current_state = resolved_state

        return resolved_state

    def get_stop_duration_minutes(self) -> float:
        """
        Calcule durée arrêt actuel en minutes.

        Lecture pure — aucun effet de bord.
        Toute la logique de transition est dans get_current_state().

        Returns:
            Minutes depuis début arrêt.
            0.0 si machine pas en STOP, UNKNOWN, ou timer non initialisé.
        """
        if self._current_state != 'STATE_STOP':
            return 0.0

        if self._stop_start_time is None:
            return 0.0

        return (datetime.now() - self._stop_start_time).total_seconds() / 60

    def get_stats(self) -> dict:
        return {
            'current_state':        self._current_state or 'UNKNOWN',
            'previous_state':       self._previous_state or 'UNKNOWN',
            'transitions_count':    self._transitions_count,
            'stop_duration_minutes': self.get_stop_duration_minutes(),
        }


# Instance globale singleton
state_manager = StateManager()
