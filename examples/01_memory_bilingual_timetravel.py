"""
Level 1 — Bilingual Agent Memory (Arabic & English) + Bi-Temporal Time-Travel.

Shows how an AI assistant remembers user updates without losing historical state:
  - Automatic contradiction resolution (old facts are closed, not deleted)
  - Natural language queries in both English and Arabic
  - Time-travel queries (`as_of`)
"""

from datetime import datetime, timezone

from memless import MemlessDB


def main() -> None:
    with MemlessDB(":memory:") as db:
        jan = datetime(2026, 1, 15, tzinfo=timezone.utc)
        may = datetime(2026, 5, 10, tzinfo=timezone.utc)

        # English & Arabic updates over time
        db.remember("Sara works at CairoTech.", valid_from=jan)
        db.remember("Sara works at NileAI.", valid_from=may)

        db.remember("أحمد يعمل في شركة النيل.", valid_from=jan)
        db.remember("أحمد يعمل في شركة المستقبل.", valid_from=may)

        print("Current (EN):", db.ask("Where does Sara work now?").answer)
        print("Current (AR):", db.ask("أحمد يعمل في أي شركة؟").answer)

        # Time-travel back to February 2026
        feb = datetime(2026, 2, 1, tzinfo=timezone.utc)
        print("Time-Travel Feb 2026 (EN):", db.ask("Where does Sara work?", as_of=feb).answer)


if __name__ == "__main__":
    main()
