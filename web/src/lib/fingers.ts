// Standard touch-typing finger assignment for a US QWERTY keyboard, keyed by
// KeyboardEvent.code (the physical key), so it is independent of Shift/Caps.

export const FINGERS = [
  "L_pinky", "L_ring", "L_middle", "L_index", "L_thumb",
  "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky",
] as const;
export type Finger = (typeof FINGERS)[number];

export const FINGER_LABEL: Record<Finger, string> = {
  L_pinky: "Left pinky", L_ring: "Left ring", L_middle: "Left middle",
  L_index: "Left index", L_thumb: "Left thumb", R_thumb: "Right thumb",
  R_index: "Right index", R_middle: "Right middle", R_ring: "Right ring",
  R_pinky: "Right pinky",
};

const rows: Array<[Finger, string[]]> = [
  ["L_pinky", ["Backquote", "Digit1", "KeyQ", "KeyA", "KeyZ", "Tab", "CapsLock", "ShiftLeft"]],
  ["L_ring", ["Digit2", "KeyW", "KeyS", "KeyX"]],
  ["L_middle", ["Digit3", "KeyE", "KeyD", "KeyC"]],
  ["L_index", ["Digit4", "Digit5", "KeyR", "KeyT", "KeyF", "KeyG", "KeyV", "KeyB"]],
  ["R_index", ["Digit6", "Digit7", "KeyY", "KeyU", "KeyH", "KeyJ", "KeyN", "KeyM"]],
  ["R_middle", ["Digit8", "KeyI", "KeyK", "Comma"]],
  ["R_ring", ["Digit9", "KeyO", "KeyL", "Period"]],
  ["R_pinky", ["Digit0", "Minus", "Equal", "KeyP", "BracketLeft", "BracketRight", "Backslash",
    "Semicolon", "Quote", "Slash", "Enter", "ShiftRight", "Backspace"]],
  ["R_thumb", ["Space"]],
];

export const CODE_TO_FINGER: Record<string, Finger> = Object.fromEntries(
  rows.flatMap(([finger, codes]) => codes.map((c) => [c, finger])),
);

// Per-key finger reassignments from the active keyboard map (split / custom keyboards, or a
// personal convention). Set by keyboardMap.ts; empty means the standard touch-typing map.
let overrides: Record<string, Finger> = {};
export function setFingerOverrides(o: Record<string, Finger>) {
  overrides = o;
}
/** Finger that should press the physical key `code` (overrides first, then the standard map). */
export function fingerForCode(code: string): Finger | null {
  return overrides[code] ?? CODE_TO_FINGER[code] ?? null;
}

// Character -> physical key + whether Shift is needed (US QWERTY).
const SHIFTED: Record<string, string> = {
  "~": "`", "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7",
  "*": "8", "(": "9", ")": "0", "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\",
  ":": ";", '"': "'", "<": ",", ">": ".", "?": "/",
};
const BASE_CODE: Record<string, string> = {
  "`": "Backquote", "-": "Minus", "=": "Equal", "[": "BracketLeft", "]": "BracketRight",
  "\\": "Backslash", ";": "Semicolon", "'": "Quote", ",": "Comma", ".": "Period",
  "/": "Slash", " ": "Space",
};

export function charToKey(ch: string): { code: string; shift: boolean } | null {
  if (/^[a-z]$/.test(ch)) return { code: `Key${ch.toUpperCase()}`, shift: false };
  if (/^[A-Z]$/.test(ch)) return { code: `Key${ch}`, shift: true };
  if (/^[0-9]$/.test(ch)) return { code: `Digit${ch}`, shift: false };
  if (ch in BASE_CODE) return { code: BASE_CODE[ch], shift: false };
  if (ch in SHIFTED) return { code: charToKey(SHIFTED[ch])!.code, shift: true };
  return null;
}

/** Finger expected to press the main key for `ch` (ignores the Shift press). */
export function expectedFinger(ch: string): Finger | null {
  const k = charToKey(ch);
  return k ? fingerForCode(k.code) : null;
}

/** Touch-typing convention: hold Shift with the hand opposite the key. */
export function expectedShift(ch: string): "ShiftLeft" | "ShiftRight" | null {
  const k = charToKey(ch);
  if (!k?.shift) return null;
  return fingerForCode(k.code)?.startsWith("L_") ? "ShiftRight" : "ShiftLeft";
}
