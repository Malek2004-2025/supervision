import pyodbc
from dotenv import load_dotenv
import os

load_dotenv()

server = os.getenv("DB_SERVER", "").strip()
database = os.getenv("DB_NAME", "").strip()
driver = os.getenv("DB_DRIVER", "ODBC Driver 17 for SQL Server").strip()

conn_str = f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};Trusted_Connection=yes"

try:
    conn = pyodbc.connect(conn_str)
    cursor = conn.cursor()
    
    for table in ["t_events", "t_notifications", "t_predictions", "hitl_unknown_states"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        count = cursor.fetchone()[0]
        print(f"{table}: {count} lignes")
    
    cursor.execute("SELECT TOP 3 event_code, predicted_criticality, classification_method, timestamp FROM t_events ORDER BY timestamp DESC")
    print("\n--- Derniers events ---")
    for row in cursor.fetchall():
        print(row)
    
    cursor.execute("SELECT TOP 3 trigger_type, send_status, recipient_email, created_at FROM t_notifications ORDER BY created_at DESC")
    print("\n--- Dernières notifications ---")
    for row in cursor.fetchall():
        print(row)
    
    conn.close()
    print("\nDB OK")
except Exception as e:
    print(f"ERREUR: {e}")