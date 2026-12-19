"""PostgreSQL access scoped to the maintenance schema."""

from contextlib import contextmanager
from hashlib import sha256
from secrets import token_urlsafe
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from app.mcp.config import MaintenanceSettings
from app.mcp.ticket_contract import TicketContent

ACCESS = """
    SELECT 1 FROM memberships m
    JOIN equipment_grants g USING (group_id)
    WHERE m.user_id = %s AND g.equipment_id = e.equipment_id
"""


class AccessDeniedError(Exception):
    pass


class EquipmentNotFoundError(Exception):
    pass


class ApprovalRequiredError(Exception):
    pass


class TicketAttemptsExhaustedError(Exception):
    pass


def approval_digest(token: str) -> bytes:
    return sha256(token.encode("utf-8")).digest()


class MaintenanceRepository:
    def __init__(self, settings: MaintenanceSettings) -> None:
        self.settings = settings

    @contextmanager
    def _session(self, user_id: str, *, write: bool = False):
        with psycopg.connect(
            self.settings.database_url.get_secret_value(),
            connect_timeout=5,
            row_factory=dict_row,
        ) as conn:
            if not write:
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute(
                "SELECT set_config('search_path', %s, true)",
                (f"{self.settings.mcp_maintenance_schema}, pg_catalog",),
            )
            conn.execute("SET LOCAL statement_timeout = '5s'")
            conn.execute("SET LOCAL lock_timeout = '4s'")
            user = conn.execute(
                "SELECT 1 FROM maintenance_users WHERE user_id = %s AND enabled"
                + (" FOR SHARE" if write else ""),
                (user_id,),
            ).fetchone()
            if user is None:
                raise AccessDeniedError
            yield conn

    def equipment(self, user_id: str) -> list[dict]:
        with self._session(user_id) as conn:
            return conn.execute(
                f"SELECT e.* FROM equipment e WHERE EXISTS ({ACCESS}) ORDER BY e.equipment_id",
                (user_id,),
            ).fetchall()

    @staticmethod
    def _equipment(conn, user_id: str, equipment_id: str, *, write: bool = False) -> dict:
        item = conn.execute(
            f"SELECT e.*, EXISTS ({ACCESS}) AS permitted "
            "FROM equipment e WHERE e.equipment_id = %s" + (" FOR SHARE OF e" if write else ""),
            (user_id, equipment_id),
        ).fetchone()
        if item is None:
            raise EquipmentNotFoundError
        if not item.pop("permitted"):
            raise AccessDeniedError
        if (
            write
            and not conn.execute(
                "SELECT 1 FROM memberships m JOIN equipment_grants g USING (group_id) "
                "WHERE m.user_id = %s AND g.equipment_id = %s FOR SHARE OF m, g",
                (user_id, equipment_id),
            ).fetchone()
        ):
            raise AccessDeniedError
        return item

    def inspect(self, user_id: str, equipment_id: str, tool: str) -> dict:
        with self._session(user_id) as conn:
            item = self._equipment(conn, user_id, equipment_id)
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

    def register_draft(self, user_id: str, workflow_id: UUID, content: TicketContent) -> None:
        with self._session(user_id, write=True) as conn:
            self._equipment(conn, user_id, content.equipment_id, write=True)
            conn.execute(
                "INSERT INTO ticket_workflows (workflow_id, user_id, equipment_id, title, "
                "description) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (workflow_id) DO NOTHING",
                (workflow_id, user_id, content.equipment_id, content.title, content.description),
            )
            self._match_contents(self._owned_workflow(conn, user_id, workflow_id), content)

    @staticmethod
    def _owned_workflow(conn, user_id: str, workflow_id: UUID, *, lock: bool = False) -> dict:
        workflow = conn.execute(
            "SELECT workflow_id, equipment_id, title, description, decision, write_attempts, "
            "ticket_id, revoked_at, "
            "revoked_at IS NULL AND approval_expires_at > clock_timestamp() AS valid "
            "FROM ticket_workflows WHERE workflow_id = %s AND user_id = %s"
            + (" FOR UPDATE" if lock else ""),
            (workflow_id, user_id),
        ).fetchone()
        if workflow is None:
            raise AccessDeniedError
        return workflow

    @staticmethod
    def _match_contents(workflow: dict, content: TicketContent) -> None:
        if any(workflow[key] != value for key, value in content.model_dump().items()):
            raise ApprovalRequiredError

    def workflow(self, user_id: str, workflow_id: UUID) -> dict:
        with self._session(user_id) as conn:
            row = self._owned_workflow(conn, user_id, workflow_id)
            self._equipment(conn, user_id, row["equipment_id"])
            return row

    def record_decision(
        self, user_id: str, workflow_id: UUID, content: TicketContent, decision: str
    ) -> None:
        if decision not in {"approve", "reject"}:
            raise ApprovalRequiredError
        with self._session(user_id, write=True) as conn:
            self._equipment(conn, user_id, content.equipment_id, write=True)
            row = self._owned_workflow(conn, user_id, workflow_id, lock=True)
            self._match_contents(row, content)
            if row["revoked_at"] is not None:
                raise ApprovalRequiredError
            if row["decision"] == decision:
                return
            if row["decision"] is not None:
                raise ApprovalRequiredError
            conn.execute(
                "UPDATE ticket_workflows SET decision = %s, decided_at = clock_timestamp(), "
                "approval_expires_at = CASE WHEN %s = 'approve' "
                "THEN clock_timestamp() + interval '10 minutes' END WHERE workflow_id = %s",
                (decision, decision, workflow_id),
            )

    def revoke_draft(self, user_id: str, workflow_id: UUID) -> None:
        with self._session(user_id, write=True) as conn:
            row = self._owned_workflow(conn, user_id, workflow_id)
            self._equipment(conn, user_id, row["equipment_id"], write=True)
            row = self._owned_workflow(conn, user_id, workflow_id, lock=True)
            if row["ticket_id"] is not None or row["revoked_at"] is not None:
                raise ApprovalRequiredError
            conn.execute(
                "UPDATE ticket_workflows SET revoked_at = clock_timestamp(), token_digest = NULL "
                "WHERE workflow_id = %s",
                (workflow_id,),
            )

    def reserve_write(self, user_id: str, workflow_id: UUID, content: TicketContent) -> str:
        with self._session(user_id, write=True) as conn:
            self._equipment(conn, user_id, content.equipment_id, write=True)
            row = self._owned_workflow(conn, user_id, workflow_id, lock=True)
            self._match_contents(row, content)
            if row["decision"] != "approve" or not row["valid"]:
                raise ApprovalRequiredError
            if row["write_attempts"] >= 2:
                raise TicketAttemptsExhaustedError
            token = token_urlsafe(32)
            conn.execute(
                "UPDATE ticket_workflows SET token_digest = %s, "
                "write_attempts = write_attempts + 1 "
                "WHERE workflow_id = %s",
                (approval_digest(token), workflow_id),
            )
            return token

    def create_ticket(self, user_id: str, content: TicketContent, token: str) -> dict:
        with self._session(user_id, write=True) as conn:
            self._equipment(conn, user_id, content.equipment_id, write=True)
            # Serialize creations and retries on the workflow. The ticket insert and
            # the durable idempotency mapping commit or roll back together.
            row = conn.execute(
                "SELECT workflow_id, equipment_id, title, description, ticket_id "
                "FROM ticket_workflows WHERE token_digest = %s AND user_id = %s "
                "AND decision = 'approve' FOR UPDATE",
                (approval_digest(token), user_id),
            ).fetchone()
            if row is None:
                raise ApprovalRequiredError
            self._match_contents(row, content)
            valid = conn.execute(
                "SELECT approval_expires_at > clock_timestamp() AS valid FROM ticket_workflows "
                "WHERE workflow_id = %s",
                (row["workflow_id"],),
            ).fetchone()["valid"]
            if not valid:
                raise ApprovalRequiredError
            ticket_id = row["ticket_id"]
            if ticket_id is None:
                ticket_id = "T-" + row["workflow_id"].hex[:30]
                conn.execute(
                    "INSERT INTO tickets (ticket_id, equipment_id, title, description, status, "
                    "created_at, created_by) VALUES (%s,%s,%s,%s,'open',clock_timestamp(),%s)",
                    (ticket_id, content.equipment_id, content.title, content.description, user_id),
                )
                conn.execute(
                    "UPDATE ticket_workflows SET ticket_id = %s WHERE workflow_id = %s",
                    (ticket_id, row["workflow_id"]),
                )
            return {
                "ticket_id": ticket_id,
                "equipment_id": content.equipment_id,
                "status": "open",
                "replayed": row["ticket_id"] is not None,
            }
