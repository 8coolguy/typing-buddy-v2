import { serve } from "@hono/node-server";
import { Hono } from "hono";
import { auth, enabledProviders } from "./auth.ts";
import { db } from "./db.ts";
import { env } from "./env.ts";
import { keyboards } from "./keyboards.ts";
import { progress } from "./progress.ts";
import { migrateApp } from "./schema.ts";

migrateApp(db);

type Variables = {
  user: typeof auth.$Infer.Session.user | null;
  session: typeof auth.$Infer.Session.session | null;
};

const app = new Hono<{ Variables: Variables }>();

// Attach the signed-in user (if any) to every request.
app.use("*", async (c, next) => {
  const result = await auth.api.getSession({ headers: c.req.raw.headers });
  c.set("user", result?.user ?? null);
  c.set("session", result?.session ?? null);
  await next();
});

// Better Auth owns everything under /api/auth: OAuth redirects and callbacks, get-session, sign-out.
app.on(["GET", "POST"], "/api/auth/*", (c) => auth.handler(c.req.raw));

app.get("/api/providers", (c) => c.json({ providers: enabledProviders }));

// Example protected route: the pattern for anything that needs a signed-in user.
app.get("/api/me", (c) => {
  const user = c.get("user");
  if (!user) return c.json({ error: "Not signed in" }, 401);
  return c.json({ user });
});

// Curriculum progress: saved lesson attempts for the signed-in user.
app.route("/api", progress);
// Saved keyboard maps for the signed-in user.
app.route("/api", keyboards);

serve({ fetch: app.fetch, port: env.port }, (info) => {
  console.log(`API on http://localhost:${info.port} (web app at ${env.baseURL})`);
  if (!enabledProviders.length) console.warn("No OAuth providers configured: set GOOGLE_* or X_* in .env");
});
