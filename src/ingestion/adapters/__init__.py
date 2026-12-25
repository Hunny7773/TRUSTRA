"""Source-specific telemetry adapters for TRUSTRA."""

from src.ingestion.adapters.aws_cloudtrail import normalize_cloudtrail_record
from src.ingestion.adapters.base import load_checkpoint, post_event, save_checkpoint
from src.ingestion.adapters.entra_id import normalize_entra_signin
from src.ingestion.adapters.linux_auth import normalize_auditd_line, normalize_syslog_auth_line

__all__ = [
    "load_checkpoint",
    "normalize_auditd_line",
    "normalize_cloudtrail_record",
    "normalize_entra_signin",
    "normalize_syslog_auth_line",
    "post_event",
    "save_checkpoint",
]
