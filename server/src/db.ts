import { DatabaseSync } from "node:sqlite";
import { env } from "./env.ts";

/** One SQLite file for Better Auth's tables and the app's own (see schema.ts). */
export const db = new DatabaseSync(env.databasePath);
db.exec("PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON;");
