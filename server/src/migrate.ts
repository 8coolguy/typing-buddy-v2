// Creates or updates the auth tables (user, session, account, verification) and the app's own tables.
import { getMigrations } from "better-auth/db/migration";
import { auth } from "./auth.ts";
import { db } from "./db.ts";
import { env } from "./env.ts";
import { migrateApp } from "./schema.ts";

const { toBeCreated, toBeAdded, runMigrations } = await getMigrations(auth.options);
if (!toBeCreated.length && !toBeAdded.length) {
  console.log(`${env.databasePath} is up to date.`);
} else {
  await runMigrations();
  const tables = [...toBeCreated, ...toBeAdded].map((t) => t.table);
  console.log(`Migrated ${env.databasePath}: ${[...new Set(tables)].join(", ")}`);
}

migrateApp(db);
console.log("App tables ready (lesson_attempt, keyboard_config).");
