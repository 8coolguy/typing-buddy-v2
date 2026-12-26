import type { DatabaseSync } from "node:sqlite";

/**
 * The app's own tables, next to Better Auth's. Idempotent: run by `npm run migrate` and at startup.
 * Add new tables with CREATE TABLE IF NOT EXISTS; change existing ones with a guarded ALTER.
 */
export function migrateApp(db: DatabaseSync) {
  db.exec(`
    CREATE TABLE IF NOT EXISTS lesson_attempt (
      id            INTEGER PRIMARY KEY AUTOINCREMENT,
      userId        TEXT    NOT NULL REFERENCES user(id) ON DELETE CASCADE,
      unitId        TEXT    NOT NULL,
      kind          TEXT    NOT NULL CHECK (kind IN ('practice', 'test')),
      wpm           REAL    NOT NULL,
      accuracy      REAL    NOT NULL,   -- % of keystrokes that were right
      textbook      REAL,               -- % of camera-checked presses made with the textbook finger; NULL = not measured
      textbookKeys  INTEGER NOT NULL DEFAULT 0, -- presses the camera could attribute to a finger
      keys          INTEGER NOT NULL,   -- character keystrokes
      durationMs    INTEGER NOT NULL,
      passed        INTEGER NOT NULL DEFAULT 0,
      details       TEXT    NOT NULL DEFAULT '{}', -- JSON: per-focus and per-finger breakdown
      createdAt     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    CREATE INDEX IF NOT EXISTS lesson_attempt_user ON lesson_attempt (userId, createdAt);

    CREATE TABLE IF NOT EXISTS keyboard_config (
      id         INTEGER PRIMARY KEY AUTOINCREMENT,
      userId     TEXT NOT NULL REFERENCES user(id) ON DELETE CASCADE,
      name       TEXT NOT NULL,
      map        TEXT NOT NULL, -- JSON KeyboardMap (web/src/lib/keyboardMap.ts)
      createdAt  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
      updatedAt  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    CREATE INDEX IF NOT EXISTS keyboard_config_user ON keyboard_config (userId, updatedAt);
  `);
}
