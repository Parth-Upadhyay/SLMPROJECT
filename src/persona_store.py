import sqlite3
import numpy as np

class PersonaStore:
    """Lightweight SQLite storage for the golden persona embedding.
    Citation: Zhang et al., 2020; Liu et al., 2022.
    """
    def __init__(self, db_path: str = "persona_store.db"):
        self.conn = sqlite3.connect(db_path)
        self._ensure_table()

    def _ensure_table(self) -> None:
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS persona (id INTEGER PRIMARY KEY, vector BLOB)"""
        )
        self.conn.commit()

    def save_vector(self, vector: np.ndarray) -> None:
        blob = vector.tobytes()
        self.conn.execute("INSERT OR REPLACE INTO persona (id, vector) VALUES (1, ?)", (blob,))
        self.conn.commit()

    def load_vector(self) -> np.ndarray | None:
        cur = self.conn.execute("SELECT vector FROM persona WHERE id=1")
        row = cur.fetchone()
        if row:
            return np.frombuffer(row[0], dtype=np.float32)
        return None
