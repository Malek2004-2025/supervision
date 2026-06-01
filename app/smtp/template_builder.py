"""
Template Builder - Construction du contenu des emails de notification.

Rôle:
    Construit le sujet et le corps des emails selon le type de déclencheur.
    Produit des messages clairs et actionnables pour le superviseur.

Design:
    Charte graphique Délice — bleu #1A5FA8, rouge #C0392B, vert #2E7D32, ambre #B7770D.
    Structure : logo-bar · status-row · grille infos · action · footer.
"""

import html
import logging
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Palette Délice — tons apaisés
# ---------------------------------------------------------------------------
_BLUE        = "#1A5FA8"
_BLUE_DARK   = "#0D3B6E"
_BLUE_LIGHT  = "#EEF4FB"
_RED         = "#C0392B"
_RED_LIGHT   = "#FEF6F5"
_GREEN       = "#2E7D32"
_GREEN_LIGHT = "#F3FAF3"
_AMBER       = "#B7770D"
_AMBER_LIGHT = "#FFFBF0"
_SLATE       = "#2D3E50"
_MUTED       = "#6B7C93"
_BORDER      = "#DCE4EF"
_SURFACE     = "#F6F8FB"
_BG          = "#F0F4F8"

# ---------------------------------------------------------------------------
# CSS partagé (injecté dans chaque email HTML)
# ---------------------------------------------------------------------------
_CSS = f"""
<style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:'Segoe UI',Tahoma,Geneva,Verdana,sans-serif}}
body{{background:{_BG};padding:20px}}
.wrapper{{max-width:640px;margin:0 auto}}
.card{{background:#fff;border-radius:10px;overflow:hidden;border:1px solid {_BORDER}}}
/* --- HEADER --- */
.logo-bar{{background:{_BLUE};padding:16px 24px;display:flex;align-items:center;justify-content:space-between}}
.logo-mark{{display:block;max-width:124px;height:auto}}
.logo-date{{font-size:11px;color:rgba(255,255,255,.55);text-align:right;line-height:1.6}}
.logo-date strong{{color:rgba(255,255,255,.85);font-weight:500}}
/* --- STATUS ROW --- */
.status-row{{padding:14px 24px;display:flex;align-items:center;gap:12px;border-bottom:1px solid {_BORDER}}}
.status-dot{{width:10px;height:10px;border-radius:50%;flex-shrink:0}}
.dot-critical{{background:#E57373}}
.dot-warning{{background:#F0B429}}
.dot-info{{background:#66BB6A}}
.status-label{{font-size:13px;font-weight:600;color:{_SLATE}}}
.status-sub{{font-size:12px;color:{_MUTED};margin-top:2px}}
/* --- BODY --- */
.body{{padding:20px 24px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:14px}}
.cell{{background:{_SURFACE};border-radius:6px;padding:9px 12px}}
.lbl{{font-size:10px;font-weight:600;color:{_MUTED};text-transform:uppercase;letter-spacing:.6px;margin-bottom:2px}}
.val{{font-size:13px;font-weight:500;color:{_SLATE}}}
.val-red{{color:{_RED}}}
.val-green{{color:{_GREEN}}}
.val-amber{{color:{_AMBER}}}
.val-blue{{color:{_BLUE}}}
/* --- ACTION BOX --- */
.action{{padding:11px 14px;font-size:13px;font-weight:500;line-height:1.55;border-left:3px solid;border-radius:0}}
.action-critical{{background:{_RED_LIGHT};border-color:#E57373;color:#7F1F1F}}
.action-warning{{background:{_AMBER_LIGHT};border-color:#F0B429;color:#7A5100}}
.action-ok{{background:{_GREEN_LIGHT};border-color:#66BB6A;color:#1B5E20}}
.action-info{{background:{_BLUE_LIGHT};border-color:#5B9BD5;color:{_BLUE_DARK}}}
/* --- SHAP TABLE --- */
.sec-title{{font-size:10px;font-weight:600;color:{_MUTED};text-transform:uppercase;letter-spacing:.6px;
            margin:16px 0 8px;padding-bottom:6px;border-bottom:1px solid {_BORDER}}}
table.shap{{width:100%;border-collapse:collapse;font-size:12px}}
table.shap th{{background:{_BLUE};color:#fff;padding:7px 10px;text-align:left;font-weight:500;font-size:11px;letter-spacing:.3px}}
table.shap td{{padding:7px 10px;border-bottom:1px solid #EEF1F5;color:{_SLATE}}}
table.shap tr:last-child td{{border-bottom:none}}
table.shap tr:nth-child(even) td{{background:{_SURFACE}}}
.t-up{{color:{_RED};font-weight:600}}
.t-down{{color:{_GREEN};font-weight:600}}
.t-stable{{color:{_BLUE};font-weight:600}}
.meta{{margin-top:14px;font-size:11px;color:{_MUTED};border-top:1px solid {_BORDER};padding-top:10px}}
/* --- FOOTER --- */
.footer{{background:{_SURFACE};padding:12px 24px;display:flex;align-items:center;justify-content:space-between;border-top:1px solid {_BORDER}}}
.footer-left{{font-size:11px;color:{_MUTED}}}
.footer-id{{font-family:Consolas,monospace;font-size:10px;color:#B0BEC5;margin-top:2px}}
.footer-right{{font-size:11px;color:{_MUTED}}}
</style>
"""


# ---------------------------------------------------------------------------
# Helpers HTML
# ---------------------------------------------------------------------------

def _logo_bar(timestamp: datetime) -> str:
    """
    Barre de logo en haut de l'email.
    Le logo est référencé via CID (Content-ID) : le client mail
    résout 'cid:logo_delice' vers l'image attachée par smtp_client.
    """
    ts = timestamp.strftime("%d/%m/%Y — %H:%M:%S")
    return (
        f'<div class="logo-bar">'
        f'  <div style="display:flex;align-items:center;gap:12px">'
        # cid: sans chevrons dans l'attribut src (RFC 2392)
        f'    <img src="cid:logo_delice" alt="Logo Délice"'
        f'         style="display:block;width:120px;height:auto;margin:0;padding:0;border:none">'
        f'  </div>'
        f'  <div class="logo-date"><strong>{ts}</strong><br>Notification automatique</div>'
        f'</div>'
    )


def _status_row(dot_class: str, label: str, subtitle: str) -> str:
    return (
        f'<div class="status-row">'
        f'  <div class="status-dot {dot_class}"></div>'
        f'  <div>'
        f'    <div class="status-label">{html.escape(label)}</div>'
        f'    <div class="status-sub">{html.escape(subtitle)}</div>'
        f'  </div>'
        f'</div>'
    )


def _footer(label: str, event_id: str = "") -> str:
    return (
        f'<div class="footer">'
        f'  <div class="footer-left">Supervision RG250'
        f'    <div class="footer-id">{html.escape(event_id)}</div>'
        f'  </div>'
        f'  <div class="footer-right">{html.escape(label)}</div>'
        f'</div>'
    )


def _cell(label: str, value: str, color_class: str = "", value_class: str = "") -> str:
    vc = f' class="{value_class}"' if value_class else ' class="val"'
    return (
        f'<div class="cell">'
        f'  <div class="lbl">{html.escape(label)}</div>'
        f'  <div{vc}>{html.escape(str(value))}</div>'
        f'</div>'
    )


def _wrap_html(inner: str) -> str:
    return (
        '<!DOCTYPE html><html lang="fr"><head><meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        + _CSS
        + '</head><body>'
        '<div class="wrapper"><div class="card">'
        + inner
        + '</div></div></body></html>'
    )


# ---------------------------------------------------------------------------
# TemplateBuilder
# ---------------------------------------------------------------------------

class TemplateBuilder:
    """
    Construit les emails de notification selon le type de déclencheur.
    Charte graphique Délice : tons apaisés bleu/rouge/vert/ambre.

    Note logo :
        Le logo est embarqué via CID par smtp_client._send_smtp().
        Aucune référence base64 ici — _logo_bar() utilise src="cid:logo_delice".
    """

    # ------------------------------------------------------------------
    # 1. Alarme critique (texte brut)
    # ------------------------------------------------------------------

    def build_alarm_critical(
        self,
        event_code: str,
        tag_plc: str,
        timestamp: datetime,
        predicted_criticality: int,
        classification_method: str,
        machine_state: Optional[str] = None,
    ) -> tuple[str, str, str]:
        """Template alarme critique. Retourne (subject, body_text, body_html)."""
        subject = f"🔴 ALARME CRITIQUE — {event_code} — RG250"
        body_text = f"""
SUPERVISION RG250 — ALARME CRITIQUE
=====================================

Machine      : RG250
Alarme       : {event_code}
Heure        : {timestamp.strftime("%d/%m/%Y %H:%M:%S")}
Criticité    : {predicted_criticality} / 2
État machine : {machine_state or "INCONNU"}

ACTION REQUISE : Vérifier immédiatement l'état de la machine.

---
Notification automatique — Supervision RG250 · Délice
        """.strip()

        severity_label = "Critique"
        timestamp_label = timestamp.strftime("%d/%m/%Y %H:%M:%S")
        inner = (
            _logo_bar(timestamp)
            + _status_row("dot-critical", f"ALARME CRITIQUE — {event_code}", f"Machine RG250 · {severity_label}")
            + '<div class="body">'
            + '  <div class="grid">'
            + _cell("Machine", "RG250", value_class="val val-blue")
            + _cell("Alarme", event_code, value_class="val val-red")
            + _cell("Heure", timestamp_label)
            + _cell("Criticité", f"{predicted_criticality} / 2", value_class="val val-red")
            + _cell("État machine", machine_state or "INCONNU")
            + '  </div>'
            + '  <div class="action action-critical">ACTION REQUISE : Vérifier immédiatement l\'état de la machine.</div>'
            + '</div>'
            + _footer(
                "Notification automatique",
                f"EVT-{timestamp.strftime('%Y%m%d-%H%M%S')}-{event_code}",
            )
        )

        return subject, body_text, _wrap_html(inner)

    # ------------------------------------------------------------------
    # 2. Alarme ML / règles — HTML Délice
    # ------------------------------------------------------------------

    def build_alarm_ml_classification(
        self,
        event_code: str,
        timestamp: datetime,
        predicted_criticality: int,
        machine_state: Optional[str] = None,
        prediction_confidence: Optional[float] = None,
        alarm_name: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Email pour alarme classifiée (ML ou règles).
        Retourne (subject, body_html) avec charte Délice.
        """
        display_name = alarm_name or event_code

        if predicted_criticality == 2:
            subject      = f"🔴 ALARME CRITIQUE — {display_name} — RG250"
            bandeau      = "Alarme critique"
            dot_class    = "dot-critical"
            action_class = "action-critical"
            action_text  = "⚠ Action requise : vérifier immédiatement l'état de la machine et de l'alarme."
            crit_class   = "val-red"
            crit_label   = "Critique"
        elif predicted_criticality == 1:
            subject      = f"⚠️ AVERTISSEMENT — {display_name} — RG250"
            bandeau      = "Avertissement"
            dot_class    = "dot-warning"
            action_class = "action-warning"
            action_text  = "👁 Recommandation : surveiller cette alarme et anticiper si la situation se dégrade."
            crit_class   = "val-amber"
            crit_label   = "Avertissement"
        else:
            subject      = f"ℹ️ ALARME CLASSIFIÉE — {display_name} — RG250"
            bandeau      = "Information"
            dot_class    = "dot-info"
            action_class = "action-ok"
            action_text  = "À titre informatif."
            crit_class   = "val-green"
            crit_label   = "Info"

        state_label = machine_state or "INCONNU"
        subtitle    = f"Machine RG250 · {crit_label}"

        inner = (
            _logo_bar(timestamp)
            + _status_row(dot_class, f"{bandeau} — {display_name}", subtitle)
            + '<div class="body">'
            + '  <div class="grid">'
            + _cell("Alarme",       display_name, value_class="val val-blue")
            + _cell("Criticité",    crit_label,   value_class=f"val {crit_class}")
            + _cell("État machine", state_label)
            + '  </div>'
            + f'  <div class="action {action_class}">{html.escape(action_text)}</div>'
            + '</div>'
            + _footer(
                "Notification automatique",
                f"EVT-{timestamp.strftime('%Y%m%d-%H%M%S')}-{event_code}",
            )
        )

        return subject, _wrap_html(inner)

    # ------------------------------------------------------------------
    # 3. Alerte prédictive HTML Délice
    # ------------------------------------------------------------------

    def build_predictive_alert_html(
        self,
        prediction: Any,
        prediction_id: str,
    ) -> tuple[str, str]:
        """Construit une alerte prédictive HTML avec charte Délice."""
        from app.features.feature_translations import TRANSLATIONS  # noqa: PLC0415

        if prediction.severite == "CRITICAL":
            icon_emoji   = "🚨"
            dot_class    = "dot-critical"
            action_class = "action-critical"
        elif prediction.severite == "WARNING":
            icon_emoji   = "⚠️"
            dot_class    = "dot-warning"
            action_class = "action-warning"
        else:
            icon_emoji   = "ℹ️"
            dot_class    = "dot-info"
            action_class = "action-info"

        # --- Scenario indicators (NO SHAP, NO Z-SCORE) -------------------
        meta      = prediction.meta or {}
        indicator_rows = ""

        # Display scenario features directly (without SHAP)
        features = meta.get("features") or {}
        if isinstance(features, dict):
            for feature_key, feature_value in list(features.items())[:3]:
                # Exclude z-scores
                if "zscore" in feature_key.lower() or "z_score" in feature_key.lower():
                    continue
                
                trans = TRANSLATIONS.get(feature_key)
                if trans:
                    feature_name = trans.get("nom", feature_key)
                    interpretation = (
                        trans["interpretation"](feature_value)
                        if isinstance(feature_value, (int, float))
                        else "Données manquantes"
                    )
                else:
                    feature_name = feature_key
                    interpretation = str(feature_value)
                
                il = interpretation.lower() if interpretation else ""
                if "baisse" in il or "diminue" in il:
                    t_cls = "t-down"
                elif "hausse" in il or "augmente" in il:
                    t_cls = "t-up"
                else:
                    t_cls = "t-stable"
                
                indicator_rows += (
                    f"<tr><td><strong>{html.escape(feature_name)}</strong></td>"
                    f"<td>{html.escape(str(feature_value))}</td>"
                    f"<td class='{t_cls}'>{html.escape(interpretation)}</td></tr>"
                )

        if not indicator_rows:
            indicator_rows = (
                "<tr><td colspan='3'>"
                "Aucun indicateur de scénario disponible"
                "</td></tr>"
            )

        temps_restant = f"{prediction.temps_restant_min} min" if prediction.temps_restant_min else "N/A"
        time_text     = prediction.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        subtitle      = (
            f"RG250 · Module {prediction.module} "
            f"· Composant : {prediction.composant} · {prediction.severite}"
        )

        subject = f"{icon_emoji} [{prediction.severite}] {prediction.panne_cible} — RG250"

        inner = (
            _logo_bar(prediction.timestamp)
            + _status_row(dot_class, f"Alerte prédictive — {prediction.panne_cible}", subtitle)
            + '<div class="body">'
            + '  <div class="grid">'
            + _cell("Module",        prediction.module)
            + _cell("Composant",     prediction.composant)
            + _cell("Anomalie",      prediction.panne_cible)
            + _cell("Temps restant", temps_restant, value_class="val val-amber")
            + '  </div>'
            + f'  <div class="action {action_class}">{html.escape(str(prediction.message))}</div>'
            + '  <div class="sec-title">Indicateurs du scénario</div>'
            + '  <table class="shap">'
            + '    <thead><tr><th>Indicateur</th><th>Valeur</th><th>Interprétation</th></tr></thead>'
            + f'  <tbody>{indicator_rows}</tbody></table>'
            + '  <div class="meta">'
            + f'    ⏰ Détection : {html.escape(time_text)} &nbsp;·&nbsp;'
            + f'    🔍 ID : {html.escape(prediction_id)} &nbsp;·&nbsp;'
            + f'    📈 Valeur : {html.escape(str(prediction.valeur_actuelle))}'
            + f' / Normale : {html.escape(str(prediction.valeur_normale))} &nbsp;·&nbsp;'
            + f'    🧩 Scénario : {html.escape(prediction.scenario_nom)}'
            + '  </div>'
            + '</div>'
            + _footer("Alerte prédictive", prediction_id)
        )

        return subject, _wrap_html(inner)

    # ------------------------------------------------------------------
    # Utilitaire : texte brut → HTML minimal
    # ------------------------------------------------------------------

    @staticmethod
    def plain_text_to_html_email(body_plain: str) -> str:
        """Encapsule un texte brut en HTML minimal."""
        escaped = html.escape(body_plain)
        return (
            '<!DOCTYPE html><html lang="fr"><head><meta charset="UTF-8"></head>'
            f'<body style="font-family:Segoe UI,sans-serif;font-size:14px;line-height:1.5">'
            f'<pre style="white-space:pre-wrap;font-family:inherit;margin:0">{escaped}</pre>'
            '</body></html>'
        )


# Singleton global
template_builder = TemplateBuilder()