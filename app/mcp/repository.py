"""Read-only access to PostgreSQL, scoped to the maintenance schema."""

from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from app.mcp.config import MaintenanceSettings

ACCESS = """
    SELECT 1 FROM memberships m
    JOIN equipment_grants g USING (group_id)
    WHERE m.user_id = %s AND g.equipment_id = e.equipment_id
"""


class AccessDeniedError(Exception):
    pass


class EquipmentNotFoundError(Exception):
    pass


class MaintenanceRepository:
    def __init__(self, settings: MaintenanceSettings) -> None:
        self.settings = settings

    @contextmanager
    def _read_session(self, user_id: str):
        with psycopg.connect(
            self.settings.database_url.get_secret_value(),
            connect_timeout=5,
            row_factory=dict_row,
        ) as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute(
                "SELECT set_config('search_path', %s, true)",
                (f"{self.settings.mcp_maintenance_schema}, pg_catalog",),
            )
            conn.execute("SET LOCAL statement_timeout = '5s'")
            user = conn.execute(
                "SELECT 1 FROM maintenance_users WHERE user_id = %s AND enabled",
                (user_id,),
            ).fetchone()
            if user is None:
                raise AccessDeniedError
            yield conn

    def equipment(self, user_id: str) -> list[dict]:
        with self._read_session(user_id) as conn:
            return conn.execute(
                f"SELECT e.* FROM equipment e WHERE EXISTS ({ACCESS}) ORDER BY e.equipment_id",
                (user_id,),
            ).fetchall()

    def inspect(self, user_id: str, equipment_id: str, tool: str) -> dict:
        with self._read_session(user_id) as conn:
            item = conn.execute(
                f"SELECT e.*, EXISTS ({ACCESS}) AS permitted "
                "FROM equipment e WHERE e.equipment_id = %s",
                (user_id, equipment_id),
            ).fetchone()
            if item is None:
                raise EquipmentNotFoundError
            if not item.pop("permitted"):
                raise AccessDeniedError
            data = {"equipment": item}
            if tool == "get_equipment_history":
                data["interventions"] = conn.execute(
                    "SELECT * FROM interventions WHERE equipment_id = %s "
                    "ORDER BY intervention_date DESC, intervention_id",
                    (equipment_id,),
                ).fetchall()
            if tool == "get_open_tickets":
                data["tickets"] = conn.execute(
                    "SELECT * FROM tickets WHERE equipment_id = %s "
                    "AND status IN ('open', 'in_progress') ORDER BY created_at DESC, ticket_id",
                    (equipment_id,),
                ).fetchall()
            return data
