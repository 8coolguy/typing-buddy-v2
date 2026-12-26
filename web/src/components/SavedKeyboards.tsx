import { useCallback, useEffect, useState } from "react";
import { authClient } from "../lib/auth";
import {
  type KeyboardConfig, contentOf, createKeyboard, deleteKeyboard, getLink, listKeyboards, setLink, updateKeyboard,
} from "../lib/keyboardConfigs";
import type { KeyboardMap } from "../lib/keyboardMap";

/**
 * Keyboard maps saved to the account, on the Keyboard tab. Save the current map as a new config, save
 * changes back to the config it was loaded from, load another one, or delete one.
 */
export function SavedKeyboards({ map, onLoad }: { map: KeyboardMap | null; onLoad: (m: KeyboardMap) => void }) {
  const { data: session } = authClient.useSession();
  const signedIn = Boolean(session?.user);
  const [configs, setConfigs] = useState<KeyboardConfig[] | null>(null);
  const [, rerender] = useState(0);
  const link = getLink(); // read every render: Clear / Import on the page unlink it too
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const refresh = useCallback(() => {
    if (signedIn) listKeyboards().then(setConfigs, (e) => setError((e as Error).message));
  }, [signedIn]);
  useEffect(refresh, [refresh]);

  // The linked config may have been deleted elsewhere.
  const current = configs?.find((c) => c.id === link?.id) ?? null;
  const dirty = Boolean(map && current && link && contentOf(map) !== link.content);

  const remember = (c: KeyboardConfig | null) => {
    setLink(c?.id ?? null, c?.map);
    rerender((n) => n + 1);
  };

  async function run(task: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await task();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const saveNew = () => run(async () => {
    const name = prompt("Name this keyboard setup", map!.name || "My keyboard")?.trim();
    if (!name) return;
    const c = await createKeyboard(name, map!);
    onLoad(c.map); // takes the saved name
    remember(c);
    refresh();
  });

  const saveChanges = () => run(async () => {
    const c = await updateKeyboard(current!.id, map!.name || current!.name, map!);
    onLoad(c.map);
    remember(c);
    refresh();
  });

  const load = (c: KeyboardConfig) => {
    if (dirty && !confirm(`Your changes to “${current!.name}” aren't saved. Load “${c.name}” anyway?`)) return;
    if (!current && map?.keys.length && !confirm(`The current map isn't saved to your account. Replace it with “${c.name}”?`)) return;
    onLoad(c.map);
    remember(c);
  };

  const remove = (c: KeyboardConfig) => run(async () => {
    if (!confirm(`Delete the saved keyboard “${c.name}”? The map on this page stays.`)) return;
    await deleteKeyboard(c.id);
    if (c.id === link?.id) remember(null);
    refresh();
  });

  return (
    <div className="field saved-keyboards">
      <span>Saved to your account</span>
      {!signedIn ? (
        <span className="small muted">Sign in to save keyboard setups and use them on other devices.</span>
      ) : (
        <>
          {current ? (
            <span className="small">
              Using <b>{current.name}</b>{dirty ? <span className="bad-text"> · unsaved changes</span> : <span className="muted"> · saved</span>}
            </span>
          ) : (
            map?.keys.length ? <span className="small muted">This map isn't saved to your account yet.</span> : null
          )}
          <div className="row">
            {current && <button className={dirty ? "primary" : ""} disabled={busy || !dirty} onClick={saveChanges}>Save changes</button>}
            <button disabled={busy || !map?.keys.length} onClick={saveNew}>{current ? "Save as new…" : "Save to account…"}</button>
          </div>
          {configs && configs.length > 0 && (
            <ul className="kb-list">
              {configs.map((c) => (
                <li key={c.id} className={c.id === current?.id ? "active" : ""}>
                  <div>
                    <b>{c.name}</b>
                    <span className="muted small">
                      {c.map.keys.length} keys{c.map.split ? " · split" : ""} · {new Date(c.updatedAt).toLocaleDateString()}
                    </span>
                  </div>
                  <div className="row">
                    {c.id !== current?.id && <button className="chip" disabled={busy} onClick={() => load(c)}>Load</button>}
                    <button className="chip" disabled={busy} onClick={() => remove(c)} aria-label={`Delete ${c.name}`}>Delete</button>
                  </div>
                </li>
              ))}
            </ul>
          )}
          {configs?.length === 0 && <span className="small muted">No saved keyboards yet.</span>}
        </>
      )}
      {error && <span className="error small">{error}</span>}
    </div>
  );
}
