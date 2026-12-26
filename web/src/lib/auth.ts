import { createAuthClient } from "better-auth/react";

// Same origin as the page: Vite proxies /api to the server (see vite.config.ts), so the session
// cookie is first-party and the cross-origin isolation headers stay intact.
export const authClient = createAuthClient();

export type Provider = "google" | "twitter";
export const PROVIDER_LABEL: Record<Provider, string> = { google: "Google", twitter: "X" };

/** Providers the server has credentials for. Empty when the server isn't running. */
export async function fetchProviders(): Promise<Provider[]> {
  try {
    const res = await fetch("/api/providers");
    if (!res.ok) return [];
    return ((await res.json()) as { providers: Provider[] }).providers;
  } catch {
    return [];
  }
}

/** Better Auth sends failed sign-ins back with ?error=<code>. Read once at load and drop it from the URL. */
const authError = (() => {
  const url = new URL(location.href);
  const code = url.searchParams.get("error");
  if (!code) return null;
  url.searchParams.delete("error");
  url.searchParams.delete("error_description");
  history.replaceState(null, "", url);
  return code.replace(/_/g, " ");
})();

export function initialAuthError(): string | null {
  return authError;
}
