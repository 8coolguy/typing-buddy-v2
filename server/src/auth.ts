import { betterAuth } from "better-auth";
import { db } from "./db.ts";
import { env } from "./env.ts";

// Sign-up and sign-in are the same flow: the first social sign-in creates the user.
export const auth = betterAuth({
  baseURL: env.baseURL,
  secret: env.secret,
  database: db,
  trustedOrigins: [env.baseURL],
  socialProviders: {
    ...(env.google && { google: { ...env.google, prompt: "select_account" } }),
    // Better Auth calls X by its old name. X only shares an email when the app has
    // "Request email from users" turned on; without it the user gets a placeholder address.
    ...(env.x && { twitter: env.x }),
  },
  telemetry: { enabled: false },
});

/** Providers with credentials set, so the web app only shows buttons that work. */
export const enabledProviders = [
  ...(env.google ? ["google" as const] : []),
  ...(env.x ? ["twitter" as const] : []),
];
