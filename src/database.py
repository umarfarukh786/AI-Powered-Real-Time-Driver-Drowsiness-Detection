"""SQLite persistence layer for monitoring sessions, events, and calibration profiles."""

from __future__ import annotations

import csv
import io
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import config


class DatabaseError(RuntimeError):
    """Raised when an SQLite connection or query operation fails."""


class DrowsinessDatabase:
    """Thread-safe SQLite repository storing metadata-only monitoring records."""

    def __init__(self, db_path: Path | str = config.DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            raise DatabaseError(f"SQLite error on '{self.db_path}': {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def initialize_schema(self) -> None:
        """Create required tables if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    duration REAL NOT NULL DEFAULT 0.0,
                    total_alerts INTEGER NOT NULL DEFAULT 0,
                    average_risk REAL NOT NULL DEFAULT 0.0,
                    maximum_risk REAL NOT NULL DEFAULT 0.0,
                    total_blinks INTEGER NOT NULL DEFAULT 0,
                    total_yawns INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS drowsiness_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    severity TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS calibration_profiles (
                    profile_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_name TEXT NOT NULL DEFAULT 'Default Driver',
                    baseline_ear REAL NOT NULL,
                    eye_threshold REAL NOT NULL,
                    calibration_date TEXT NOT NULL
                );
                """
            )

    def create_session(self, start_time: str) -> int:
        """Insert a new monitoring session and return its generated session_id."""
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO sessions (start_time) VALUES (?);",
                (start_time,),
            )
            return int(cursor.lastrowid)

    def finalize_session(
        self,
        session_id: int,
        end_time: str,
        duration: float,
        total_alerts: int,
        average_risk: float,
        maximum_risk: float,
        total_blinks: int = 0,
        total_yawns: int = 0,
    ) -> None:
        """Update session summary statistics when monitoring stops."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET end_time = ?,
                    duration = ?,
                    total_alerts = ?,
                    average_risk = ?,
                    maximum_risk = ?,
                    total_blinks = ?,
                    total_yawns = ?
                WHERE session_id = ?;
                """,
                (
                    end_time,
                    round(float(duration), 2),
                    int(total_alerts),
                    round(float(average_risk), 2),
                    round(float(maximum_risk), 2),
                    int(total_blinks),
                    int(total_yawns),
                    int(session_id),
                ),
            )

    def insert_event(
        self,
        session_id: int,
        timestamp: str,
        event_type: str,
        risk_score: float,
        severity: str,
    ) -> int:
        """Record a drowsiness event for a given session."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO drowsiness_events (session_id, timestamp, event_type, risk_score, severity)
                VALUES (?, ?, ?, ?, ?);
                """,
                (int(session_id), timestamp, event_type, round(float(risk_score), 2), severity),
            )
            return int(cursor.lastrowid)

    def get_events(
        self,
        event_type: Optional[str] = None,
        date_prefix: Optional[str] = None,
        session_id: Optional[int] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """Retrieve event history with optional type, date prefix (YYYY-MM-DD), and session filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if event_type and event_type != "ALL":
            clauses.append("event_type = ?")
            params.append(event_type)
        if date_prefix:
            clauses.append("timestamp LIKE ?")
            params.append(f"{date_prefix}%")
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(int(session_id))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT event_id, session_id, timestamp, event_type, risk_score, severity
            FROM drowsiness_events
            {where_sql}
            ORDER BY event_id DESC
            LIMIT ?;
        """
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [dict(row) for row in rows]

    def get_distinct_event_types(self) -> List[str]:
        """Return distinct logged event types for UI filter dropdowns."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT event_type FROM drowsiness_events ORDER BY event_type ASC;"
            ).fetchall()
            return [str(row["event_type"]) for row in rows]

    def get_sessions(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve recorded monitoring sessions ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, start_time, end_time, duration, total_alerts,
                       average_risk, maximum_risk, total_blinks, total_yawns
                FROM sessions
                ORDER BY session_id DESC
                LIMIT ?;
                """,
                (int(limit),),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single session record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT session_id, start_time, end_time, duration, total_alerts,
                       average_risk, maximum_risk, total_blinks, total_yawns
                FROM sessions
                WHERE session_id = ?;
                """,
                (int(session_id),),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_session_analytics(self) -> Dict[str, Any]:
        """Compute aggregate analytics across all recorded sessions."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total_sessions,
                       COALESCE(SUM(duration), 0.0) AS total_duration,
                       COALESCE(SUM(total_alerts), 0) AS total_alerts,
                       COALESCE(AVG(average_risk), 0.0) AS mean_risk,
                       COALESCE(MAX(maximum_risk), 0.0) AS peak_risk
                FROM sessions;
                """
            ).fetchone()
            return dict(row) if row is not None else {}

    def save_calibration_profile(
        self,
        baseline_ear: float,
        eye_threshold: float,
        calibration_date: str,
        profile_name: str = "Default Driver",
    ) -> int:
        """Persist a calibrated driver baseline profile."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO calibration_profiles (profile_name, baseline_ear, eye_threshold, calibration_date)
                VALUES (?, ?, ?, ?);
                """,
                (profile_name, round(float(baseline_ear), 4), round(float(eye_threshold), 4), calibration_date),
            )
            return int(cursor.lastrowid)

    def get_calibration_profiles(self) -> List[Dict[str, Any]]:
        """Return saved calibration profiles newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT profile_id, profile_name, baseline_ear, eye_threshold, calibration_date
                FROM calibration_profiles
                ORDER BY profile_id DESC;
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def get_latest_calibration_profile(self, profile_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return the most recent calibration profile, optionally filtered by driver name."""
        with self._connect() as conn:
            if profile_name:
                row = conn.execute(
                    """
                    SELECT profile_id, profile_name, baseline_ear, eye_threshold, calibration_date
                    FROM calibration_profiles
                    WHERE profile_name = ?
                    ORDER BY profile_id DESC
                    LIMIT 1;
                    """,
                    (profile_name,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT profile_id, profile_name, baseline_ear, eye_threshold, calibration_date
                    FROM calibration_profiles
                    ORDER BY profile_id DESC
                    LIMIT 1;
                    """
                ).fetchone()
            return dict(row) if row is not None else None

    def export_session_report_csv(self, session_id: int) -> str:
        """Serialize a session summary and its events into CSV format."""
        session = self.get_session(session_id)
        if session is None:
            raise DatabaseError(f"Session {session_id} does not exist.")
        events = self.get_events(session_id=session_id, limit=5000)

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["SESSION SUMMARY"])
        writer.writerow(list(session.keys()))
        writer.writerow(list(session.values()))
        writer.writerow([])
        writer.writerow(["DROWSINESS EVENTS"])
        writer.writerow(["event_id", "session_id", "timestamp", "event_type", "risk_score", "severity"])
        for ev in reversed(events):
            writer.writerow(
                [ev["event_id"], ev["session_id"], ev["timestamp"], ev["event_type"], ev["risk_score"], ev["severity"]]
            )
        return buf.getvalue()

    def export_events_csv(self, events: Optional[List[Dict[str, Any]]] = None) -> str:
        """Serialize a list of event dictionaries into CSV format."""
        rows = events if events is not None else self.get_events(limit=5000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["event_id", "session_id", "timestamp", "event_type", "risk_score", "severity"])
        for ev in rows:
            writer.writerow(
                [ev["event_id"], ev["session_id"], ev["timestamp"], ev["event_type"], ev["risk_score"], ev["severity"]]
            )
        return buf.getvalue()

    def clear_monitoring_history(self) -> None:
        """Delete all logged sessions and events (keeps calibration profiles)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM drowsiness_events;")
            conn.execute("DELETE FROM sessions;")
