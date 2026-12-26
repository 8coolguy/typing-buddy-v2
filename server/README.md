# Typing Buddy v2 server

Accounts for the web app. Hono on Node, [Better Auth](https://www.better-auth.com) for sign-in,
SQLite through Node's built-in `node:sqlite` (file at `data/auth.db`, git-ignored).

Sign-up and sign-in are the same thing: the first time someone continues with Google or X, an
account is created. There are no passwords.

## Run it

```bash
cd server
npm install
cp .env.example .env    # then fill it in (below)
npm run migrate         # creates the user/session/account/verification tables
npm run dev             # http://localhost:8787
```

Run the web app (`cd web && npm run dev`) alongside it. Vite proxies `/api` to this server, so the
browser only ever talks to `http://localhost:5173`: the session cookie is first-party, and the
cross-origin isolation headers the model page needs stay in place.

Run `npm run migrate` again after upgrading Better Auth or adding plugins that need new columns.
The app's own tables (`src/schema.ts`: `lesson_attempt`, `keyboard_config`) are also created when the server starts.

## Setting up the providers

A provider shows up in the Sign in menu only when both its ID and secret are in `.env`.

**Secret.** `BETTER_AUTH_SECRET` signs session cookies: `openssl rand -base64 32`.

**Google.** In [Google Cloud console → Credentials](https://console.cloud.google.com/apis/credentials),
create an OAuth client ID of type *Web application* (set up the consent screen first if asked).

- Authorized JavaScript origin: `http://localhost:5173`
- Authorized redirect URI: `http://localhost:5173/api/auth/callback/google`

Put the client ID and secret in `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET`. While the consent
screen is in *Testing*, only the test users you list can sign in.

**X.** In the [X developer portal](https://developer.x.com/en/portal/dashboard), open your app →
*User authentication settings*:

- App permissions: Read. Type of app: *Web App, Automated App or Bot* (a confidential client)
- Callback URI: `http://localhost:5173/api/auth/callback/twitter` (Better Auth still calls X "twitter")
- Website URL: anything valid, e.g. your GitHub repo
- Turn on **Request email from users** if you want real email addresses. That needs a privacy
  policy and terms URL. Without it, X users get a placeholder address
  (`…@placeholder.invalid`) and can still sign in.

Copy the **OAuth 2.0** Client ID and Client Secret (not the API key) into `X_CLIENT_ID` /
`X_CLIENT_SECRET`.

## Routes

| Route | What |
|---|---|
| `/api/auth/*` | Better Auth: `sign-in/social`, `callback/:provider`, `get-session`, `sign-out`, … |
| `/api/providers` | Which providers are configured, for the Sign in menu |
| `/api/me` | Example protected route: the signed-in user, or 401 |
| `POST /api/attempts` | Save a finished Learn practice round or test (signed in) |
| `GET /api/progress` | Per-unit summary, all-time summary (best/avg speed, avg accuracy and textbook over tests), last 500 attempts (signed in) |
| `GET/POST /api/keyboards`, `PUT/DELETE /api/keyboards/:id` | Saved keyboard maps (signed in, max 50) |

Every request gets `c.get("user")` / `c.get("session")` from the middleware in `src/index.ts`
(null when signed out); copy `/api/me` for new routes that need a user.

## Caveats

- `BETTER_AUTH_URL` is the one origin OAuth returns to. The LAN https dev server
  (`npm run dev:https`, port 5174) won't complete sign-in unless you point `BETTER_AUTH_URL` and the
  providers' callback URIs at that address. Google only allows https or `localhost` there.
- Profile pictures load with `crossOrigin="anonymous"` because the page is cross-origin isolated;
  if a provider's image host doesn't send CORS headers, the menu falls back to initials.
