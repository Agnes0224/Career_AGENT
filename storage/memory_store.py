"""SQLite-backed memory persistence for recommendations and preferences."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from core.config import DB_PATH


class MemoryStore:
    """Small SQLite memory store for recommendation history and user preferences."""

    def __init__(self, db_path: str | Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def initialize(self) -> None:
        """Create memory tables if they do not already exist."""
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recommendation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_url TEXT NOT NULL,
                    repo_name TEXT,
                    final_score REAL,
                    target_role TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_url TEXT,
                    feedback_type TEXT,
                    feedback_json TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preference_rules (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS filtering_rules (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def load_context(self) -> dict:
        """Load memory into a compact context object for graph state."""
        with self.connect() as conn:
            recommended = [
                row[0]
                for row in conn.execute(
                    "SELECT DISTINCT repo_url FROM recommendation_history ORDER BY created_at DESC LIMIT 100"
                )
            ]
            rejected = [
                row[0]
                for row in conn.execute(
                    "SELECT DISTINCT repo_url FROM user_feedback WHERE feedback_type = 'rejected' ORDER BY created_at DESC LIMIT 100"
                )
            ]
            preferences = {
                key: json.loads(value)
                for key, value in conn.execute("SELECT key, value_json FROM preference_rules")
            }
            filters = {
                key: json.loads(value)
                for key, value in conn.execute("SELECT key, value_json FROM filtering_rules")
            }
        return {
            "recommended_repo_urls": recommended,
            "rejected_repo_urls": rejected,
            "preference_rules": preferences,
            "filtering_rules": filters,
        }

    def save_recommendations(self, projects: list[dict], target_role: str) -> None:
        """Persist evaluated project recommendations."""
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO recommendation_history (repo_url, repo_name, final_score, target_role)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        project.get("html_url", ""),
                        project.get("full_name") or project.get("name", ""),
                        project.get("final_score", 0),
                        target_role,
                    )
                    for project in projects
                    if project.get("html_url")
                ],
            )

    def save_feedback(self, repo_url: str, feedback_type: str, feedback: dict[str, Any] | None = None) -> None:
        """Persist user feedback such as rejection or preference comments."""
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO user_feedback (repo_url, feedback_type, feedback_json) VALUES (?, ?, ?)",
                (repo_url, feedback_type, json.dumps(feedback or {})),
            )

    def upsert_preference_rule(self, key: str, value: Any) -> None:
        """Store or update a preference rule."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO preference_rules (key, value_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = CURRENT_TIMESTAMP
                """,
                (key, json.dumps(value)),
            )

    def upsert_filtering_rule(self, key: str, value: Any) -> None:
        """Store or update a filtering rule."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO filtering_rules (key, value_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = CURRENT_TIMESTAMP
                """,
                (key, json.dumps(value)),
            )

