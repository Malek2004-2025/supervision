"""
Acquisition/file_reader.py : 
Lecteur incrémental de fichier PME - Acquisition de données brutes.

Rôle:
    Lit de manière incrémentale un fichier PME/XML, mémorise l'offset et gère
    les cas de troncature/rewrite. Assure une reprise robuste après interruption.

Fonctionnalités principales:
    - Lecture incrémentale avec gestion offset (JSON persistance sur disque)
    - Détection de rewrite/troncature fichier et reset automatique
    - Buffer avec débordement maîtrisé
    - Retry automatique sur absence fichier
    - Logging détaillé des erreurs et states d'acquisition

Format attendu (une ligne par Variable) :
    <Variable><Tag>R00470</Tag><EventCode>...</EventCode><Value>10</Value><Date>2026-04-05 12:00:01</Date></Variable>

Points d'implémentation clés:
    - Offset confirmé uniquement après extraction réussie
    - Offset persisté en JSON → reprise correcte après crash/redémarrage
    - Polling strict : lignes hors intervalle ignorées définitivement
    - Overflow limit depuis config
    - Retry load event_codes avec backoff exponentiel
"""

import json
import time
import re
import logging
from pathlib import Path

from app.core.config import settings
from app.core.database import load_event_codes
from app.parsing.line_format import extract_tag, build_line

# Logging centralisé — configuré dans main.py
logger = logging.getLogger(__name__)


class FileReader:

    def __init__(self):
        self.file_path = Path(settings.PME_FILE_PATH)
        self.offset_file = Path(settings.OFFSET_FILE_PATH)  # ex: data/offset.json

        self.offset: int = 0
        self._last_mtime_ns: int = 0
        self._xml_partial_line: str = ""
        self.buffer: list[str] = []
        self.overflow_buffer: list[str] = []
        self._cycle_count: int = 0
        self._last_event_codes_reload_attempt_ts: float = 0.0
        self._event_codes_reload_cooldown_sec: float = 60.0

        # Timestamp de la dernière lecture acceptée par tag
        self.last_read_time: dict[str, float] = {}

        # Restaurer l'offset depuis le disque (fix crash/redémarrage)
        self._load_offset()

        # Chargement event_codes avec retry + backoff
        self.event_codes: dict = self._load_event_codes_with_retry()

    # =========================================================================
    # Persistance offset JSON
    # =========================================================================

    def _load_offset(self) -> None:
        """
        Restaure l'offset depuis le fichier JSON.
        Si le fichier n'existe pas (premier démarrage) → offset = 0, normal.
        Si le fichier est corrompu → offset = 0 + warning.
        """
        try:
            data = json.loads(self.offset_file.read_text(encoding="utf-8"))
            self.offset = data.get("offset", 0)
            self._last_mtime_ns = data.get("mtime_ns", 0)
            logger.info(f"[FILE_READER] Offset restauré depuis JSON : {self.offset}")
        except FileNotFoundError:
            logger.info("[FILE_READER] Pas d'offset sauvegardé — départ depuis 0")
        except Exception as e:
            logger.warning(
                f"[FILE_READER] Lecture offset JSON échouée : {e} — départ depuis 0"
            )

    def _save_offset(self) -> None:
        """
        Persiste l'offset courant sur disque.
        Appelé uniquement après extraction réussie.
        Si la sauvegarde échoue → warning mais pas d'exception (non bloquant).
        """
        try:
            self.offset_file.parent.mkdir(parents=True, exist_ok=True)
            self.offset_file.write_text(
                json.dumps({"offset": self.offset, "mtime_ns": self._last_mtime_ns}),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning(f"[FILE_READER] Sauvegarde offset JSON échouée : {e}")

    # =========================================================================
    # Retry load event_codes
    # =========================================================================

    def _load_event_codes_with_retry(self, max_attempts: int = 3) -> dict:
        """
        Tente de charger t_event_codes avec backoff exponentiel.
        Si tous les essais échouent → retourne {} → mode dégradé.
        Tous les tags seront ignorés jusqu'au prochain chargement réussi.
        """
        for attempt in range(max_attempts):
            try:
                codes = load_event_codes()
                logger.info(f"[FILE_READER] event_codes chargés — {len(codes)} tags")
                return codes
            except Exception as e:
                wait = 2 ** attempt  # backoff : 1s, 2s, 4s
                logger.warning(
                    f"[FILE_READER] Échec chargement event_codes "
                    f"(tentative {attempt + 1}/{max_attempts}) : {e} — "
                    f"retry dans {wait}s"
                )
                if attempt < max_attempts - 1:
                    time.sleep(wait)

        logger.error(
            f"[FILE_READER] Impossible de charger event_codes après "
            f"{max_attempts} tentatives — démarrage en mode dégradé"
        )
        return {}

    # =========================================================================
    # Vérification fichier
    # =========================================================================

    def _check_file(self) -> bool:
        """Vérifie si le fichier existe et est lisible."""
        if not self.file_path.exists():
            logger.warning(f"[FILE_READER] Fichier introuvable : {self.file_path}")
            return False
        return True

    # =========================================================================
    # Lecture incrémentale — une ligne par <Variable>
    # =========================================================================

    def read_new_lines(self) -> list[str]:
        """Lit les nouvelles données XML et les convertit en lignes canoniques."""
        if not self._check_file():
            return []

        try:
            stat = self.file_path.stat()
            current_size = stat.st_size
            current_mtime_ns = stat.st_mtime_ns

            # Fichier tronqué ou recréé → reset complet
            if current_size < self.offset:
                logger.info(
                    "[FILE_READER] Fichier XML réinitialisé détecté — offset remis à 0"
                )
                self._reset_state()

            # Fichier modifié sans croissance (rewrite complet)
            elif (
                current_size == self.offset
                and current_mtime_ns != self._last_mtime_ns
            ):
                logger.warning(
                    "[FILE_READER] Fichier XML modifié sans croissance "
                    "(rewrite) — reprise depuis le début"
                )
                self._reset_state()

            # Aucun nouvel octet
            if current_size == self.offset:
                self._last_mtime_ns = current_mtime_ns
                return []

            # --- Lecture des nouveaux octets ---
            # new_offset noté ici mais self.offset pas encore modifié
            new_offset = current_size

            with open(self.file_path, "rb") as f:
                f.seek(self.offset)
                raw_bytes = f.read()

            if not raw_bytes:
                return []

            chunk = raw_bytes.decode("utf-8", errors="ignore")
            if not chunk:
                return []

            # Reconstituer les lignes avec le résidu du cycle précédent
            text = self._xml_partial_line + chunk
            lines = text.splitlines()

            # Conserver la dernière ligne incomplète pour le prochain cycle
            if text and not text.endswith("\n"):
                self._xml_partial_line = lines.pop() if lines else text
            else:
                self._xml_partial_line = ""

            new_lines: list[str] = []

            for raw_line in lines:
                line = raw_line.strip()
                if not line:
                    continue

                # Format attendu : <Variable>...</Variable> sur une seule ligne
                if "<Variable>" not in line or "</Variable>" not in line:
                    logger.debug(f"[FILE_READER] Ligne ignorée (format inattendu) : {line!r}")
                    continue

                tag, valeur, date = self._extract_variable_fields(line)

                if not tag:
                    logger.warning("[FILE_READER] Variable ignorée : Tag absent")
                    continue
                if not valeur:
                    logger.warning(
                        f"[FILE_READER] Variable ignorée ({tag}) : Value absente"
                    )
                    continue
                if not date:
                    logger.warning(
                        f"[FILE_READER] Variable ignorée ({tag}) : Date absente"
                    )
                    continue

                new_lines.append(build_line(tag, valeur, date))

            # Offset confirmé UNIQUEMENT après extraction réussie
            self.offset = new_offset
            self._last_mtime_ns = current_mtime_ns

            # Persistance offset sur disque
            self._save_offset()

            if new_lines:
                logger.info(
                    f"[FILE_READER] {len(new_lines)} variable(s) XML extraite(s)"
                )

            return new_lines

        except PermissionError:
            logger.error(f"[FILE_READER] Permission refusée : {self.file_path}")
            return []
        except UnicodeDecodeError:
            logger.error(f"[FILE_READER] Encodage invalide : {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"[FILE_READER] Erreur inattendue lecture XML : {e}")
            # self.offset inchangé → cycle suivant relit les mêmes octets
            return []

    def _reset_state(self) -> None:
        """
        Réinitialise l'état complet : offset mémoire + JSON + résidu ligne.
        Appelé sur troncature ou rewrite du fichier.
        """
        self.offset = 0
        self._last_mtime_ns = 0
        self._xml_partial_line = ""
        self._save_offset()  # Persiste le reset pour survivre à un crash immédiat

    # =========================================================================
    # Extraction XML — une ligne par Variable
    # =========================================================================

    def _extract_variable_fields(self, line: str) -> tuple[str, str, str]:
        """
        Extrait Tag, Value et Date depuis une ligne XML sur une seule ligne.
        Retourne ("", "", "") si la ligne est malformée.
        """
        tag = self._extract_tag_value(line, "Tag")
        valeur = self._extract_tag_value(line, "Value")
        date = self._extract_tag_value(line, "Date")
        return tag, valeur, date

    @staticmethod
    def _extract_tag_value(line: str, tag_name: str) -> str:
        match = re.search(rf"<{tag_name}>(.*?)</{tag_name}>", line)
        return match.group(1).strip() if match else ""

    # =========================================================================
    # Filtrage polling
    # =========================================================================

    def _try_add_to_buffer(self, line: str, now: float) -> str:
        """
        Tente d'ajouter une ligne au buffer.

        Retourne :
        - 'discard' : tag inconnu OU polling pas écoulé → ignoré définitivement
        - 'keep'    : polling OK mais buffer plein → mettre en overflow
        - 'added'   : ajouté au buffer avec succès

        Ordre strict :
        a. Tag absent de event_codes → 'discard'
        b. Polling pas encore écoulé → 'discard' (PAS overflow)
        c. Buffer plein → 'keep'
        d. Sinon → ajout + mise à jour last_read_time → 'added'
        """
        tag = extract_tag(line)
        if tag is None:
            logger.warning(f"[FILE_READER] Ligne malformée ignorée : {line!r}")
            return "discard"

        # a. Tag inconnu
        if tag not in self.event_codes:
            logger.debug(f"[FILE_READER] Tag inconnu ignoré : {tag}")
            return "discard"

        # b. Polling pas encore écoulé
        polling_interval = self.event_codes[tag]["polling_interval_sec"]
        last_read = self.last_read_time.get(tag, 0)
        if now - last_read < polling_interval:
            return "discard"

        # c. Buffer plein
        if len(self.buffer) >= settings.BUFFER_MAX_SIZE:
            return "keep"

        # d. Ajout au buffer
        self.last_read_time[tag] = now
        self.buffer.append(line)
        return "added"

    # =========================================================================
    # Remplissage buffer
    # =========================================================================

    def _fill_buffer(self) -> None:
        """
        Remplit le buffer depuis l'overflow puis depuis le fichier.
        - 'added'   → consommée
        - 'discard' → perdue définitivement
        - 'keep'    → retourne en overflow
        """
        overflow_limit = settings.OVERFLOW_MAX_SIZE

        # 1) Tenter de vider l'overflow vers le buffer
        if self.overflow_buffer:
            now = time.time()
            remaining: list[str] = []
            for line in self.overflow_buffer:
                status = self._try_add_to_buffer(line, now)
                if status == "keep":
                    remaining.append(line)
            self.overflow_buffer = remaining

            # Buffer toujours plein → pas la peine de lire le fichier
            if len(self.buffer) >= settings.BUFFER_MAX_SIZE:
                return

        # 2) Lire les nouvelles lignes du fichier
        new_lines = self.read_new_lines()
        if not new_lines:
            return

        now = time.time()
        for line in new_lines:
            status = self._try_add_to_buffer(line, now)

            if status in ("added", "discard"):
                continue

            # 'keep' → overflow si place disponible
            if len(self.overflow_buffer) >= overflow_limit:
                logger.warning(
                    f"[FILE_READER] Overflow buffer plein ({overflow_limit}) "
                    "— ligne ignorée"
                )
                continue
            self.overflow_buffer.append(line)

    def flush_buffer(self) -> list[str]:
        """Retourne toutes les lignes du buffer et le vide."""
        lines = self.buffer.copy()
        self.buffer.clear()
        if lines:
            logger.info(
                f"[FILE_READER] Buffer vidé — {len(lines)} ligne(s) envoyées au parsing"
            )
        return lines

    # =========================================================================
    # run_cycle
    # =========================================================================

    def run_cycle(self) -> list[str]:
        """
        Exécute un cycle de lecture.
        - Log réduit : uniquement tous les LOG_CYCLE_INTERVAL cycles
          ou si des lignes ont été trouvées.
        - Si event_codes vide : tentative de rechargement (max 1 essai).
        """
        self._cycle_count += 1

        if self._cycle_count % settings.LOG_CYCLE_INTERVAL == 0:
            logger.info(f"[FILE_READER] Cycle {self._cycle_count}")

        # Retry si mode dégradé
        if not self.event_codes:
            now = time.time()
            if (
                now - self._last_event_codes_reload_attempt_ts
                < self._event_codes_reload_cooldown_sec
            ):
                return []

            self._last_event_codes_reload_attempt_ts = now
            logger.warning("[FILE_READER] event_codes vide — tentative de rechargement")
            self.event_codes = self._load_event_codes_with_retry(max_attempts=1)
            if self.event_codes:
                logger.info(
                    f"[FILE_READER] event_codes rechargés — {len(self.event_codes)} tags"
                )
            else:
                logger.error("[FILE_READER] Rechargement échoué — cycle ignoré")
                return []

        self._fill_buffer()
        result = self.flush_buffer()

        if result:
            logger.info(
                f"[FILE_READER] Cycle {self._cycle_count} — "
                f"{len(result)} ligne(s) envoyées au parsing"
            )

        return result
