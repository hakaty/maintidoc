"""Configuration shared by the local server and the maintenance initializer."""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class MaintenanceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: SecretStr
    mcp_maintenance_schema: str = Field(
        default="maintidoc_maintenance",
        pattern=r"^maintidoc_maintenance(_[a-z0-9]{1,24})?$",
    )
