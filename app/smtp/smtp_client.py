"""
SMTP Client - Connexion et envoi d'emails de notification.

Rôle:
    Établit la connexion au serveur SMTP et envoie les emails
    de notification. Persiste chaque envoi dans t_notifications.

Fonctionnalités principales:
    - Connexion SMTP via TLS (port 587)
    - Envoi email avec retry (3 tentatives)
    - Logo embarqué inline via CID (compatible Outlook, Gmail, Thunderbird)
    - Persistance dans t_notifications (PENDING → SENT / FAILED)
    - Logging envoi avec statut détaillé
    - Gestion erreurs connexion robuste

Points d'implémentation clés:
    - Paramètres SMTP depuis settings (config.py)
    - Connexion ouverte/fermée à chaque envoi (pas de connexion persistante)
    - INSERT t_notifications avant envoi (statut PENDING)
    - UPDATE statut après envoi (SENT ou FAILED)
    - retry_count incrémenté à chaque échec
    - Utilise get_connection() depuis core/database.py
"""

import logging
import smtplib
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.core.database import get_connection

logger = logging.getLogger(__name__)

MAX_RETRY = 3

# Chemin vers le fichier logo (à la racine du projet)
LOGO_PATH = Path(__file__).parent.parent.parent / "static" / "logo.png"


class SMTPClient:
    """
    Envoie les emails de notification et persiste dans t_notifications.

    Le logo Délice est attaché à chaque email en tant que ressource inline
    via Content-ID <logo_delice>, référencé dans le HTML par cid:logo_delice.
    Cette approche est compatible avec Outlook, Gmail (web), Thunderbird
    et Apple Mail — contrairement au base64 embarqué dans src=.
    """

    def send(
        self,
        trigger_type: str,
        trigger_ref_id: Optional[int],
        recipient_email: str,
        subject: str,
        body_html: str,
    ) -> bool:
        """
        Envoie un email et persiste le résultat dans t_notifications.

        Args:
            trigger_type    : 'ALARM_CRITICAL', 'OEE_LOW', 'SHIFT_SUMMARY'
            trigger_ref_id  : id référence dans t_events ou t_oee
            recipient_email : destinataire
            subject         : sujet email
            body_html       : corps email en HTML (logo référencé via cid:logo_delice)

        Returns:
            True si envoi réussi, False sinon.
        """
        # INSERT t_notifications avec statut PENDING
        notification_id = self._insert_notification(
            trigger_type=trigger_type,
            trigger_ref_id=trigger_ref_id,
            recipient_email=recipient_email,
            subject=subject,
            body_html=body_html,
        )

        # Tentatives d'envoi
        for attempt in range(1, MAX_RETRY + 1):
            try:
                self._send_smtp(recipient_email, subject, body_html)

                # Succès — UPDATE statut SENT
                if notification_id:
                    self._update_notification_status(
                        notification_id=notification_id,
                        status="SENT",
                        retry_count=attempt - 1,
                    )

                logger.info(
                    f"[SMTP] Email envoyé — trigger={trigger_type} "
                    f"recipient={recipient_email} attempt={attempt}"
                )
                return True

            except Exception as e:
                logger.warning(
                    f"[SMTP] Tentative {attempt}/{MAX_RETRY} échouée : {e}"
                )

        # Échec définitif — UPDATE statut FAILED
        if notification_id:
            self._update_notification_status(
                notification_id=notification_id,
                status="FAILED",
                retry_count=MAX_RETRY,
            )

        logger.error(
            f"[SMTP] Échec envoi après {MAX_RETRY} tentatives — "
            f"trigger={trigger_type} recipient={recipient_email}"
        )
        return False

    def _send_smtp(self, recipient_email: str, subject: str, body_html: str) -> None:
        """
        Construit et envoie le message MIME avec logo inline (CID).

        Structure MIME :
            multipart/related          ← enveloppe qui lie HTML + ressources
            ├── text/html              ← corps email (référence cid:logo_delice)
            └── image/png (inline)     ← logo avec Content-ID: <logo_delice>
        """
        # Enveloppe racine multipart/related
        # (lie le HTML à ses ressources embarquées)
        msg_root = MIMEMultipart("related")
        msg_root["From"]    = settings.SMTP_SENDER
        msg_root["To"]      = recipient_email
        msg_root["Subject"] = subject

        # Partie alternative : texte brut + HTML
        # (le texte brut sert de fallback pour les clients sans HTML)
        msg_alternative = MIMEMultipart("alternative")
        msg_root.attach(msg_alternative)

        body_plain = (
            "Vous avez reçu une alerte de supervision RG250. "
            "Veuillez consulter cet email dans un client compatible HTML."
        )
        msg_alternative.attach(MIMEText(body_plain, "plain", "utf-8"))
        msg_alternative.attach(MIMEText(body_html,  "html",  "utf-8"))

        # Logo inline via Content-ID
        # Les <> sont obligatoires dans le header Content-ID (RFC 2392)
        # mais absents dans l'attribut src du HTML (src="cid:logo_delice")
        if LOGO_PATH.exists():
            with open(LOGO_PATH, "rb") as f:
                img = MIMEImage(f.read(), _subtype="png")
            img.add_header("Content-ID", "<logo_delice>")
            img.add_header("Content-Disposition", "inline", filename="logo.png")
            msg_root.attach(img)
        else:
            logger.warning(f"[SMTP] Logo introuvable : {LOGO_PATH} — email envoyé sans logo")

        # Envoi SMTP
        with smtplib.SMTP(settings.SMTP_SERVER, settings.SMTP_PORT) as server:
            server.ehlo()
            if settings.SMTP_USE_TLS:
                server.starttls()
                server.ehlo()
                server.login(settings.SMTP_SENDER, settings.SMTP_PASSWORD)
            server.sendmail(
                settings.SMTP_SENDER,
                recipient_email,
                msg_root.as_string(),
            )

    def _insert_notification(
        self,
        trigger_type: str,
        trigger_ref_id: Optional[int],
        recipient_email: str,
        subject: str,
        body_html: str,
    ) -> Optional[int]:
        """INSERT dans t_notifications avec statut PENDING. Retourne l'id inséré."""
        sql_with_body = """
            INSERT INTO t_notifications (
                machine_id, timestamp, trigger_type, trigger_ref_id,
                recipient_email, subject, body_html,
                send_status, retry_count, created_at
            )
            OUTPUT INSERTED.id
            VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', 0, GETDATE())
        """
        sql_without_body = """
            INSERT INTO t_notifications (
                machine_id, timestamp, trigger_type, trigger_ref_id,
                recipient_email, subject,
                send_status, retry_count, created_at
            )
            OUTPUT INSERTED.id
            VALUES (?, ?, ?, ?, ?, ?, 'PENDING', 0, GETDATE())
        """
        try:
            conn   = get_connection()
            cursor = conn.cursor()
            try:
                cursor.execute(sql_with_body, (
                    "RG250", datetime.now(), trigger_type, trigger_ref_id,
                    recipient_email, subject, body_html,
                ))
            except Exception as first_error:
                logger.warning(
                    f"[SMTP] INSERT sans body_html utilisé (colonne absente ?) : {first_error}"
                )
                cursor.execute(sql_without_body, (
                    "RG250", datetime.now(), trigger_type, trigger_ref_id,
                    recipient_email, subject,
                ))
            row = cursor.fetchone()
            conn.commit()
            cursor.close()
            conn.close()
            return row[0] if row else None
        except Exception as e:
            logger.error(f"[SMTP] Erreur INSERT t_notifications : {e}")
            return None

    def _update_notification_status(
        self,
        notification_id: int,
        status: str,
        retry_count: int,
    ) -> None:
        """Met à jour le statut d'une notification dans t_notifications."""
        sql = """
            UPDATE t_notifications
            SET send_status = ?,
                retry_count = ?,
                sent_at     = CASE WHEN ? = 'SENT' THEN GETDATE() ELSE NULL END
            WHERE id = ?
        """
        try:
            conn   = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (status, retry_count, status, notification_id))
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            logger.error(f"[SMTP] Erreur UPDATE t_notifications : {e}")


# Singleton global
smtp_client = SMTPClient()