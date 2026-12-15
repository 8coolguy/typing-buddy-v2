// Records webcam video plus a keystroke log on the same clock, and packages
// both into one zip per quote: video.webm, keystrokes.json, meta.json.
// Layout matches ml/data/README.md ("Our own typing sessions").
import { zipSync, strToU8 } from "fflate";
import type { Finger } from "./fingers";
import type { Quote } from "./quotes";

export const SCHEMA_VERSION = 1;

export type KeyEventLog = {
  type: "down" | "up";
  key: string;
  code: string;
  /** ms since MediaRecorder started; same clock as the video (KeyboardEvent.timeStamp based). */
  t_ms: number;
  repeat: boolean;
  shift: boolean;
  /** Fields below only on keydown events that type or delete a character. */
  target_index?: number;
  target_char?: string;
  expected_finger?: Finger | null;
  expected_shift?: "ShiftLeft" | "ShiftRight" | null;
  /** Finger that owns the physical key pressed (from the layout map, NOT from the camera). */
  key_finger?: Finger | null;
  correct?: boolean;
};

export type FrameLog = {
  /** Frame capture/presentation time, ms since recording start. */
  t_ms: number;
  media_time_s: number;
  presented_frames: number;
};

export type SessionMeta = {
  participant_id: string;
  camera_placement: "top-down" | "front" | "side" | "other";
  preview_mirrored: boolean;
};

export type RecordedSession = {
  id: string;
  quote: Quote;
  createdAt: Date;
  durationMs: number;
  keyCount: number;
  frameCount: number;
  zip: Blob;
};

function pickMimeType(): string {
  const candidates = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
  return candidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
}

export class SessionRecorder {
  readonly id = `${new Date().toISOString().replace(/[:.]/g, "-")}_${Math.random().toString(36).slice(2, 8)}`;
  private recorder: MediaRecorder;
  private chunks: Blob[] = [];
  private startPerf = 0;
  private startEpoch = 0;
  private started: Promise<void>;
  private keys: KeyEventLog[] = [];
  private frames: FrameLog[] = [];
  private frameHandle = 0;
  private stopped = false;
  readonly mimeType: string;

  private stream: MediaStream;
  private video: HTMLVideoElement;
  private quote: Quote;
  private meta: SessionMeta;

  constructor(stream: MediaStream, video: HTMLVideoElement, quote: Quote, meta: SessionMeta) {
    this.stream = stream;
    this.video = video;
    this.quote = quote;
    this.meta = meta;
    this.mimeType = pickMimeType();
    this.recorder = new MediaRecorder(stream, {
      mimeType: this.mimeType || undefined,
      videoBitsPerSecond: 8_000_000,
    });
    this.recorder.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    this.started = new Promise((resolve) => {
      this.recorder.onstart = () => {
        this.startPerf = performance.now();
        this.startEpoch = Date.now();
        resolve();
      };
    });
    this.recorder.start(1000);
    this.watchFrames();
  }

  ready() {
    return this.started;
  }

  get isRecording() {
    return this.startPerf > 0 && !this.stopped;
  }

  private watchFrames() {
    if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) return;
    const onFrame: VideoFrameRequestCallback = (now, md) => {
      if (this.stopped) return;
      if (this.startPerf > 0) {
        const t = (md.captureTime ?? md.expectedDisplayTime ?? now) - this.startPerf;
        if (t >= 0) {
          this.frames.push({
            t_ms: round(t),
            media_time_s: md.mediaTime,
            presented_frames: md.presentedFrames,
          });
        }
      }
      this.frameHandle = this.video.requestVideoFrameCallback(onFrame);
    };
    this.frameHandle = this.video.requestVideoFrameCallback(onFrame);
  }

  /** Log a keyboard event. `extra` carries typing-target info for keydowns. */
  logKey(e: KeyboardEvent, extra: Partial<KeyEventLog> = {}) {
    if (!this.isRecording) return;
    this.keys.push({
      type: e.type === "keyup" ? "up" : "down",
      key: e.key,
      code: e.code,
      t_ms: round(e.timeStamp - this.startPerf),
      repeat: e.repeat,
      shift: e.shiftKey,
      ...extra,
    });
  }

  /** Stop and package. Pass null `result` to discard. */
  async stop(result: { completed: boolean; wpm: number; accuracy: number } | null): Promise<RecordedSession | null> {
    if (this.stopped) return null;
    await this.started;
    this.stopped = true;
    if ("cancelVideoFrameCallback" in this.video) this.video.cancelVideoFrameCallback(this.frameHandle);
    const durationMs = performance.now() - this.startPerf;
    const done = new Promise<void>((r) => (this.recorder.onstop = () => r()));
    this.recorder.stop();
    await done;
    if (!result) return null;

    const video = new Blob(this.chunks, { type: this.mimeType || "video/webm" });
    const track = this.stream.getVideoTracks()[0];
    const settings = track?.getSettings() ?? {};
    const ext = this.mimeType.includes("mp4") ? "mp4" : "webm";

    const metaJson = {
      schema_version: SCHEMA_VERSION,
      session_id: this.id,
      created_at: new Date(this.startEpoch).toISOString(),
      recording_start_epoch_ms: this.startEpoch,
      duration_ms: round(durationMs),
      participant_id: this.meta.participant_id || "anonymous",
      keyboard_layout: "qwerty-us",
      finger_map: "touch-typing-standard",
      camera: {
        label: track?.label ?? "",
        width: settings.width,
        height: settings.height,
        frame_rate: settings.frameRate,
        placement: this.meta.camera_placement,
      },
      preview_mirrored: this.meta.preview_mirrored,
      recording_mirrored: false,
      video_file: `video.${ext}`,
      video_mime_type: this.mimeType,
      clock: "t_ms values are ms since MediaRecorder 'start' (performance.now clock); video time 0 ~= t_ms 0",
      quote: { id: this.quote.id, text: this.quote.text, author: this.quote.author },
      result,
      user_agent: navigator.userAgent,
    };

    // Video is already compressed: store it, deflate only the JSON.
    const zipped = zipSync({
      [this.id]: {
        [`video.${ext}`]: [new Uint8Array(await video.arrayBuffer()), { level: 0 }],
        "keystrokes.json": strToU8(JSON.stringify({ session_id: this.id, events: this.keys, frames: this.frames })),
        "meta.json": strToU8(JSON.stringify(metaJson, null, 2)),
      },
    });
    return {
      id: this.id,
      quote: this.quote,
      createdAt: new Date(this.startEpoch),
      durationMs,
      keyCount: this.keys.filter((k) => k.type === "down").length,
      frameCount: this.frames.length,
      zip: new Blob([zipped.slice().buffer], { type: "application/zip" }),
    };
  }
}

function round(x: number) {
  return Math.round(x * 100) / 100;
}

export function downloadBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
