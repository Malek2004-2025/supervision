# features_cache.py
import threading
from datetime import datetime

_lock = threading.Lock()

# Le cache : une seule entrée par machine, mise à jour à chaque cycle
_cache = {
    "RG250": {
        "updated_at": None,
        "features": {}   # les 62 clés
    }
}

def update(machine_id: str, snapshot: dict):
    """
    Appelé par chaque scénario après compute().
    Fusionne les nouvelles valeurs non-None dans le cache existant.
    Les None n'écrasent PAS une valeur déjà présente.
    """
    with _lock:
        existing = _cache.setdefault(machine_id, {"updated_at": None, "features": {}})
        for key, val in snapshot.items():
            if val is not None:
                existing["features"][key] = val
        existing["updated_at"] = datetime.now().isoformat()

def get_snapshot(machine_id: str) -> dict:
    """
    Retourne le snapshot complet au moment de l'appel.
    Utilisé lors d'une confirmation superviseur pour alimenter t_training_dataset.
    """
    with _lock:
        entry = _cache.get(machine_id, {})
        return dict(entry.get("features", {}))

def get_updated_at(machine_id: str) -> str | None:
    with _lock:
        return _cache.get(machine_id, {}).get("updated_at")