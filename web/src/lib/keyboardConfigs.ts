// Keyboard maps saved to the account (server/src/keyboards.ts). The working map stays in localStorage
// (keyboardMap.ts) so every page keeps reading it the same way; loading a saved config copies it there,
// and we remember which config it came from to offer "save changes".
import { type KeyboardMap, parseMap } from "./keyboardMap";

export interface KeyboardConfig {
  id: number;
  name: string;
  map: KeyboardMap;
  createdAt: string;
  updatedAt: string;
}

const LINK = "tb2-keyboard-config-link";

/** Which saved config the local map came from, and its content when last saved or loaded. */
interface Link { id: number; content: string }

/** Map content without bookkeeping fields, to tell whether it changed since saving. */
export const contentOf = (m: KeyboardMap) => {
  const { updated_at: _updated, ...rest } = m;
  return JSON.stringify(rest);
};

export function getLink(): Link | null {
  try {
    return JSON.parse(localStorage.getItem(LINK) ?? "null");
  } catch {
    return null;
  }
}

export function setLink(id: number | null, map?: KeyboardMap) {
  if (id === null || !map) localStorage.removeItem(LINK);
  else localStorage.setItem(LINK, JSON.stringify({ id, content: contentOf(map) } satisfies Link));
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, { ...init, headers: { "content-type": "application/json", ...init?.headers } });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error ?? `Request failed (${res.status})`);
  return body as T;
}

const parse = (c: KeyboardConfig): KeyboardConfig => ({ ...c, map: parseMap(JSON.stringify(c.map)) });

export async function listKeyboards(): Promise<KeyboardConfig[]> {
  return (await call<{ keyboards: KeyboardConfig[] }>("/keyboards")).keyboards.map(parse);
}

export async function createKeyboard(name: string, map: KeyboardMap): Promise<KeyboardConfig> {
  return parse((await call<{ keyboard: KeyboardConfig }>("/keyboards", { method: "POST", body: JSON.stringify({ name, map }) })).keyboard);
}

export async function updateKeyboard(id: number, name: string, map: KeyboardMap): Promise<KeyboardConfig> {
  return parse((await call<{ keyboard: KeyboardConfig }>(`/keyboards/${id}`, { method: "PUT", body: JSON.stringify({ name, map }) })).keyboard);
}

export async function deleteKeyboard(id: number): Promise<void> {
  await call(`/keyboards/${id}`, { method: "DELETE" });
}
