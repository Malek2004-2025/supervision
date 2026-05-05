from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from datetime import datetime
from typing import Optional
from app.core.database import get_connection

router = APIRouter(prefix="/api", tags=["arrets"])




class ArretPlanifie(BaseModel):
    type_arret: str
    debut_arret: datetime
    fin_arret: datetime
    operateur: str
    commentaire: Optional[str] = None


@router.post("/arrets", status_code=201)
def creer_arret(arret: ArretPlanifie):
    duree = (arret.fin_arret - arret.debut_arret).total_seconds() / 60
    if duree <= 0:
        raise HTTPException(status_code=400, detail="La fin doit être après le début.")
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO t_arrets_planifies
                (type_arret, debut_arret, fin_arret, duree_minutes, operateur, commentaire)
            VALUES (?, ?, ?, ?, ?, ?)
        """, arret.type_arret, arret.debut_arret, arret.fin_arret,
             round(duree, 2), arret.operateur, arret.commentaire)
        conn.commit()
        conn.close()
        return {"message": "Arrêt enregistré.", "duree_minutes": round(duree, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/arrets")
def lister_arrets(limit: int = 20):
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT TOP (?) id, type_arret, debut_arret, fin_arret,
                           duree_minutes, operateur, commentaire
            FROM t_arrets_planifies
            ORDER BY debut_arret DESC
        """, limit)
        rows = cursor.fetchall()
        conn.close()
        return [
            {
                "id": r[0], "type_arret": r[1],
                "debut_arret": r[2].isoformat(), "fin_arret": r[3].isoformat(),
                "duree_minutes": r[4], "operateur": r[5], "commentaire": r[6]
            }
            for r in rows
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))