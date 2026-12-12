"""Run once before the workers boot: apply migrations and fail jobs orphaned by a previous crash."""
from __future__ import annotations
from alembic import command
from alembic.config import Config
from .core.settings import ROOT


def migrate():
    cfg = Config(str(ROOT / "alembic.ini")); cfg.set_main_option("script_location", str(ROOT / "backend" / "migrations"))
    command.upgrade(cfg, "head")


def main() -> int:
    migrate()
    from .services import jobs
    n = jobs.fail_orphans()
    print(f"migrations applied; {n} orphaned job(s) failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
