"""Safe local account provisioning: python -m api.manage bootstrap-admin."""
from __future__ import annotations

import argparse
import getpass
import sys
from dataclasses import replace

from .auth import bootstrap_admin
from .config import load_settings
from .db import Database


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ArUco PostgreSQL account administration")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("upgrade", help="Apply database migrations")
    bootstrap = subparsers.add_parser("bootstrap-admin", help="Create the very first account only")
    bootstrap.add_argument("--email", help="Administrator email (otherwise prompted)")
    args = parser.parse_args(argv)
    settings = load_settings()
    database = Database(settings.database_url)
    try:
        database.upgrade()
        if args.command == "upgrade":
            print("Database migrations applied.")
            return 0
        email = args.email or input("First administrator email: ").strip()
        # Never accept passwords as command arguments, shell history, or defaults.
        password = getpass.getpass("Administrator password (at least 12 characters): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Passwords do not match.", file=sys.stderr)
            return 1
        created = bootstrap_admin(database, replace(settings, bootstrap_admin_email=email,
                                                    bootstrap_admin_password=password))
        if not created:
            print("No changes: database already contains accounts.")
            return 1
        print("First administrator created.")
        return 0
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        database.engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
