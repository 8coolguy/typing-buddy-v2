"""Touch-typing finger map, same as web/src/lib/fingers.ts (keyed by KeyboardEvent.code)."""

FINGERS = ["L_pinky", "L_ring", "L_middle", "L_index", "L_thumb", "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky"]

_ROWS = {
    "L_pinky": ["Backquote", "Digit1", "KeyQ", "KeyA", "KeyZ", "Tab", "CapsLock", "ShiftLeft"],
    "L_ring": ["Digit2", "KeyW", "KeyS", "KeyX"],
    "L_middle": ["Digit3", "KeyE", "KeyD", "KeyC"],
    "L_index": ["Digit4", "Digit5", "KeyR", "KeyT", "KeyF", "KeyG", "KeyV", "KeyB"],
    "R_index": ["Digit6", "Digit7", "KeyY", "KeyU", "KeyH", "KeyJ", "KeyN", "KeyM"],
    "R_middle": ["Digit8", "KeyI", "KeyK", "Comma"],
    "R_ring": ["Digit9", "KeyO", "KeyL", "Period"],
    "R_pinky": ["Digit0", "Minus", "Equal", "KeyP", "BracketLeft", "BracketRight", "Backslash",
                "Semicolon", "Quote", "Slash", "Enter", "ShiftRight", "Backspace"],
    "R_thumb": ["Space"],
}
CODE_TO_FINGER = {code: finger for finger, codes in _ROWS.items() for code in codes}

TIP = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}


def tip_of(finger: str) -> int:
    return TIP[finger[2:]]


def side_of(finger: str) -> str:
    return "left" if finger.startswith("L_") else "right"


def finger_at(hand: str, joint: int) -> str | None:
    for name, j in TIP.items():
        if j == joint:
            return f"{'L' if hand == 'left' else 'R'}_{name}"
    return None


def finger_for(code: str, overrides: dict | None = None) -> str | None:
    return (overrides or {}).get(code) or CODE_TO_FINGER.get(code)
