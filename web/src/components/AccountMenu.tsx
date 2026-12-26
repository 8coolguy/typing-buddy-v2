import { useEffect, useRef, useState } from "react";
import { PROVIDER_LABEL, authClient, fetchProviders, initialAuthError, type Provider } from "../lib/auth";

/** Sign in (which also signs up on first use) with Google or X, and sign out. Lives in the header. */
export function AccountMenu() {
  const { data, isPending } = authClient.useSession();
  const [providers, setProviders] = useState<Provider[] | null>(null);
  const [error, setError] = useState<string | null>(initialAuthError);
  const [open, setOpen] = useState(error !== null); // reopen to show why a sign-in failed
  const [busy, setBusy] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchProviders().then(setProviders);
  }, []);

  // Close on outside click or Escape.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  async function signIn(provider: Provider) {
    setBusy(true);
    setError(null);
    // Leaves the page for the provider, then comes back to the current tab.
    const back = location.pathname + location.hash;
    const { error } = await authClient.signIn.social({ provider, callbackURL: back, errorCallbackURL: location.pathname });
    if (error) {
      setError(error.message ?? "Could not start sign-in");
      setBusy(false);
    }
  }

  async function signOut() {
    setBusy(true);
    await authClient.signOut();
    setBusy(false);
    setOpen(false);
  }

  const user = data?.user;
  if (isPending) return <div className="account" />;

  return (
    <div className="account" ref={rootRef}>
      {user ? (
        <button className="account-btn" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          <Avatar name={user.name} image={user.image} />
          <span>{user.name}</span>
        </button>
      ) : (
        <button onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          Sign in
        </button>
      )}
      {open && (
        <div className="account-pop panel">
          {user ? (
            <>
              <p className="account-who">
                <b>{user.name}</b>
                {!user.email.endsWith("@placeholder.invalid") && <span className="muted">{user.email}</span>}
              </p>
              <button onClick={signOut} disabled={busy}>
                Sign out
              </button>
            </>
          ) : (
            <>
              <h2>Sign in or create an account</h2>
              {providers === null ? (
                <p className="muted">Loading…</p>
              ) : providers.length === 0 ? (
                <p className="muted">
                  Sign-in isn't available: the server isn't running or has no providers set up. See <code>server/README.md</code>.
                </p>
              ) : (
                providers.map((p) => (
                  <button key={p} className="provider-btn" onClick={() => signIn(p)} disabled={busy}>
                    Continue with {PROVIDER_LABEL[p]}
                  </button>
                ))
              )}
            </>
          )}
          {error && <p className="error">Sign-in failed: {error}</p>}
        </div>
      )}
    </div>
  );
}

/** Profile picture, or initials when there is none or it fails to load. */
function Avatar({ name, image }: { name: string; image?: string | null }) {
  const [failed, setFailed] = useState(false);
  if (image && !failed) {
    // crossOrigin: the page is cross-origin isolated (COEP), so a no-cors image would be blocked.
    return <img className="avatar" src={image} alt="" crossOrigin="anonymous" referrerPolicy="no-referrer" onError={() => setFailed(true)} />;
  }
  const initials = name.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]!.toUpperCase()).join("");
  return <span className="avatar">{initials || "?"}</span>;
}
