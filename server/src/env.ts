import { existsSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";

if (existsSync(".env")) process.loadEnvFile(".env");

function required(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is not set. Copy server/.env.example to server/.env and fill it in.`);
  return value;
}

/** Both halves of an OAuth client, or null when the provider isn't configured. */
function oauthClient(prefix: string) {
  const clientId = process.env[`${prefix}_CLIENT_ID`];
  const clientSecret = process.env[`${prefix}_CLIENT_SECRET`];
  return clientId && clientSecret ? { clientId, clientSecret } : null;
}

const databasePath = process.env.DATABASE_PATH ?? "data/auth.db";
mkdirSync(dirname(databasePath), { recursive: true });

export const env = {
  secret: required("BETTER_AUTH_SECRET"),
  baseURL: process.env.BETTER_AUTH_URL ?? "http://localhost:5173",
  port: Number(process.env.PORT ?? 8787),
  databasePath,
  google: oauthClient("GOOGLE"),
  x: oauthClient("X"),
};
