"""
SMTP Client - Connexion et envoi d'emails de notification.

Rôle:
    Établit la connexion au serveur SMTP et envoie les emails
    de notification. Persiste chaque envoi dans t_notifications.

Fonctionnalités principales:
    - Connexion SMTP via TLS (port 587)
    - Envoi email avec retry (3 tentatives)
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
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional, Union, List

from app.core.config import settings
from app.core.database import get_connection

logger = logging.getLogger(__name__)

MAX_RETRY = 3


class SMTPClient:
    """
    Envoie les emails de notification et persiste dans t_notifications.
    """

    def send(
        self,
        trigger_type: str,
        trigger_ref_id: Optional[int],
        recipient_email: Optional[Union[str, List[str]]],
        subject: str,
        body_text: str,
        html_body_text: Optional[str] = None,
    ) -> bool:
        """
        Envoie un email et persiste le résultat dans t_notifications.

        Args:
            trigger_type    : 'ALARM_CRITICAL', 'OEE_LOW', 'SHIFT_SUMMARY'
            trigger_ref_id  : id référence dans t_events ou t_oee
            recipient_email : destinataire
            subject         : sujet email
            body_text       : corps email en texte plain

        Returns:
            True si envoi réussi, False sinon.
        """
        # Sérialiser la liste de destinataires pour la persistance
        if isinstance(recipient_email, (list, tuple)):
            recipient_for_db = ",".join(recipient_email)
        else:
            recipient_for_db = recipient_email or ""

        # INSERT t_notifications avec statut PENDING
        notification_id = self._insert_notification(
            trigger_type=trigger_type,
            trigger_ref_id=trigger_ref_id,
            recipient_email=recipient_for_db,
            subject=subject,
            body_text=body_text,
        )

        # Tentatives d'envoi
        for attempt in range(1, MAX_RETRY + 1):
            try:
                self._send_smtp(recipient_email, subject, body_text, html_body_text)

                # Succès — UPDATE statut SENT
                if notification_id:
                    self._update_notification_status(
                        notification_id=notification_id,
                        status="SENT",
                        retry_count=attempt - 1,
                    )

                logger.info(
                    f"[SMTP] Email envoyé — trigger={trigger_type} "
                    f"recipient={recipient_for_db} attempt={attempt}"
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
            f"trigger={trigger_type} recipient={recipient_for_db}"
        )
        return False

    def _send_smtp(
        self,
        recipient_email: Optional[Union[str, List[str]]],
        subject: str,
        body_text: str,
        html_body_text: Optional[str] = None,
    ):
        msg = MIMEMultipart("alternative")
        msg["From"] = settings.SMTP_SENDER

        # Supporte recipient_email comme str ou liste/tuple de str
        if recipient_email is None:
            recipients: List[str] = []
            msg["To"] = ""
        elif isinstance(recipient_email, (list, tuple)):
            recipients = list(recipient_email)
            msg["To"] = ", ".join(recipients)
        else:
            recipients = [recipient_email]
            msg["To"] = recipient_email

        msg["Subject"] = subject
        msg.attach(MIMEText(body_text, "plain", "utf-8"))
        if html_body_text:
            msg.attach(MIMEText(html_body_text, "html", "utf-8"))

        with smtplib.SMTP(settings.SMTP_SERVER, settings.SMTP_PORT) as server:
            server.ehlo()

            if settings.SMTP_USE_TLS:
                server.starttls()
                server.ehlo()
                server.login(settings.SMTP_SENDER, settings.SMTP_PASSWORD)

            # 🔥 IMPORTANT : ENVOI EMAIL — sendmail accepte une liste de recipients
            server.sendmail(
                settings.SMTP_SENDER,
                recipients,
                msg.as_string(),
            )

    
    def _insert_notification(
        self,
        trigger_type: str,
        trigger_ref_id: Optional[int],
        recipient_email: str,
        subject: str,
        body_text: str,
    ) -> Optional[int]:
        """
        Insère une notification dans t_notifications avec statut PENDING.
        Retourne l'id inséré.
        """
        sql = """
            INSERT INTO t_notifications (
                machine_id,
                timestamp,
                trigger_type,
                trigger_ref_id,
                recipient_email,
                subject,
                body_text,
                send_status,
                retry_count,
                created_at
            )
            OUTPUT INSERTED.id
            VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', 0, GETDATE())
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (
                "RG250",
                datetime.now(),
                trigger_type,
                trigger_ref_id,
                recipient_email,
                subject,
                body_text,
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
        """
        Met à jour le statut d'une notification dans t_notifications.
        """
        sql = """
            UPDATE t_notifications
            SET send_status = ?,
                retry_count = ?,
                sent_at     = CASE WHEN ? = 'SENT' THEN GETDATE() ELSE NULL END
            WHERE id = ?
        """

        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute(sql, (status, retry_count, status, notification_id))
            conn.commit()
            cursor.close()
            conn.close()

        except Exception as e:
            logger.error(f"[SMTP] Erreur UPDATE t_notifications : {e}")


# Singleton global
smtp_client = SMTPClient()