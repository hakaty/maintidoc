"""Apply the versioned schema and initialize the synthetic records."""

from pathlib import Path

import psycopg
from psycopg import sql

from app.mcp.config import MaintenanceSettings

HERE = Path(__file__).parent
MIGRATIONS = (
    ("001", HERE / "schema_v001.sql"),
    ("002", HERE / "schema_v002.sql"),
    ("003", HERE / "schema_v003.sql"),
)


def initialize(settings: MaintenanceSettings) -> None:
    schema = settings.mcp_maintenance_schema
    with psycopg.connect(settings.database_url.get_secret_value(), connect_timeout=5) as conn:
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (schema,),
        )
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        conn.execute("SELECT set_config('search_path', %s, true)", (f"{schema}, pg_catalog",))
        conn.execute("CREATE TABLE IF NOT EXISTS schema_versions (version text PRIMARY KEY)")
        for version, path in MIGRATIONS:
            if (
                conn.execute(
                    "SELECT 1 FROM schema_versions WHERE version = %s", (version,)
                ).fetchone()
                is None
            ):
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_versions VALUES (%s)", (version,))
        conn.execute((HERE / "demo_data.sql").read_text(encoding="utf-8"))


def main() -> int:
    try:
        initialize(MaintenanceSettings())
    except (ValueError, psycopg.Error):
        print("Initialisation impossible. Vérifiez la configuration et l’accès PostgreSQL.")
        return 1
    print("Schéma et données pédagogiques de maintenance initialisés.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
