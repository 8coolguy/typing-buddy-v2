// Where each physical key is in the camera image, for any keyboard (standard, split, ortholinear,
// custom). Made on the Keyboard page by pressing a key and clicking it. Positions are raw
// (unmirrored) video pixels, so a map is only valid while the camera and keyboard stay put.
import { type Finger, setFingerOverrides } from "./fingers";

export const KEYBOARD_MAP_VERSION = 1;

export interface MappedKey {
  code: string; // KeyboardEvent.code the key sends
  x: number;
  y: number;
}

export interface KeyboardMap {
  schema_version: number;
  name: string;
  frame_size: [number, number]; // video width, height when mapped
  keys: MappedKey[]; // a code may appear more than once (e.g. Space on both thumb clusters)
  /** Finger that should press a key, where it differs from standard touch typing. */
  finger_overrides: Record<string, Finger>;
  /** Split board: each half can move on its own, so re-aligning fits each half separately. */
  split?: boolean;
  updated_at: string;
}

const STORE = "tb2-keyboard-map";

export function emptyMap(width: number, height: number): KeyboardMap {
  return {
    schema_version: KEYBOARD_MAP_VERSION, name: "My keyboard", frame_size: [width, height], keys: [],
    finger_overrides: {}, updated_at: new Date().toISOString(),
  };
}

export function loadMap(): KeyboardMap | null {
  try {
    const raw = localStorage.getItem(STORE);
    return raw ? parseMap(raw) : null;
  } catch {
    return null;
  }
}

export function saveMap(map: KeyboardMap | null) {
  if (map) localStorage.setItem(STORE, JSON.stringify({ ...map, updated_at: new Date().toISOString() }));
  else localStorage.removeItem(STORE);
  applyFingerOverrides(map);
}

export function parseMap(text: string): KeyboardMap {
  const m = JSON.parse(text) as KeyboardMap;
  if (!Array.isArray(m.keys) || !Array.isArray(m.frame_size)) throw new Error("Not a keyboard map file");
  return { ...m, finger_overrides: m.finger_overrides ?? {} };
}

/** Make the Type page's expected fingers follow the map. */
export function applyFingerOverrides(map: KeyboardMap | null) {
  setFingerOverrides(map?.finger_overrides ?? {});
}

export const positionsOf = (map: KeyboardMap, code: string) => map.keys.filter((k) => k.code === code);

/** Key positions scaled to a video of size w x h (the map may have been made at another resolution). */
export function scaledPositions(map: KeyboardMap, code: string, w: number, h: number) {
  const sx = w / map.frame_size[0];
  const sy = h / map.frame_size[1];
  return positionsOf(map, code).map((k) => ({ x: k.x * sx, y: k.y * sy }));
}

/** Short label for a key code: KeyA -> A, Digit1 -> 1, ShiftLeft -> ⇧L. */
export function codeLabel(code: string): string {
  const named: Record<string, string> = {
    Space: "␣", Backspace: "⌫", Enter: "⏎", Tab: "⇥", CapsLock: "⇪", ShiftLeft: "⇧L", ShiftRight: "⇧R",
    ControlLeft: "⌃L", ControlRight: "⌃R", AltLeft: "⌥L", AltRight: "⌥R", MetaLeft: "◆L", MetaRight: "◆R",
    Backquote: "`", Minus: "-", Equal: "=", BracketLeft: "[", BracketRight: "]", Backslash: "\\",
    Semicolon: ";", Quote: "'", Comma: ",", Period: ".", Slash: "/", Escape: "Esc",
    ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓",
  };
  return named[code] ?? code.replace(/^Key|^Digit/, "");
}

/** Keys typing practice needs: the letters, digits, punctuation, Space, Shift, Enter, Backspace. */
export const ESSENTIAL_CODES = [
  ..."QWERTYUIOPASDFGHJKLZXCVBNM".split("").map((c) => `Key${c}`),
  ..."1234567890".split("").map((d) => `Digit${d}`),
  "Backquote", "Minus", "Equal", "BracketLeft", "BracketRight", "Backslash", "Semicolon", "Quote",
  "Comma", "Period", "Slash", "Space", "ShiftLeft", "ShiftRight", "Enter", "Backspace", "Tab",
];
