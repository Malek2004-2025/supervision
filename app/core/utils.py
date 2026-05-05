def get_shift(hour_of_day: int) -> str:
    """
    Retourne le shift métier à partir de l'heure (0-23).

    - MATIN : 06:00 à 13:59
    - SOIR  : 14:00 à 21:59
    - NUIT  : 22:00 à 05:59
    """
    if 6 <= hour_of_day < 14:
        return "MATIN"
    if 14 <= hour_of_day < 22:
        return "SOIR"
    if hour_of_day >= 22 or hour_of_day < 6:
        return "NUIT"

    # Fallback défensif si valeur inattendue
    return "NUIT"
