MOCK_DATA = {
    "GET_ALARMS": [
        {"id": 1, "type": "Surchauffe", "machine": "M-12", "timestamp": "2026-04-20 08:30"},
        {"id": 2, "type": "Pression basse", "machine": "M-07", "timestamp": "2026-04-20 09:15"},
    ],
    "GET_PRODUCTION": [
        {"shift": "Matin", "pieces": 342, "rejects": 12},
        {"shift": "Soir", "pieces": 298, "rejects": 8},
    ],
    "UNKNOWN": [
        {"info": "Aucune donnée simulée pour cette question."}
    ]
}

def mock_run_sql(intent):
    return MOCK_DATA.get(intent, MOCK_DATA["UNKNOWN"])