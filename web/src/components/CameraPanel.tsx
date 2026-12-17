import { useEffect, useState, type RefObject } from "react";
import type { SessionMeta } from "../lib/recorder";

type Props = {
  videoRef: RefObject<HTMLVideoElement | null>;
  stream: MediaStream | null;
  onStream: (s: MediaStream | null) => void;
  recordEnabled: boolean;
  onRecordEnabled: (v: boolean) => void;
  meta: SessionMeta;
  onMeta: (m: SessionMeta) => void;
  recording: boolean;
};

export function CameraPanel({
  videoRef, stream, onStream, recordEnabled, onRecordEnabled, meta, onMeta, recording,
}: Props) {
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [error, setError] = useState("");

  async function refreshDevices() {
    const all = await navigator.mediaDevices.enumerateDevices();
    setDevices(all.filter((d) => d.kind === "videoinput"));
  }

  async function start(id = deviceId) {
    setError("");
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setError(`The camera is blocked on plain http at ${location.hostname}: browsers only allow it on localhost or https. `
        + `Open https://${location.hostname}:5174/ (npm run dev:https) or tunnel: ssh -L 5173:localhost:5173 ${location.hostname}.`);
      return;
    }
    try {
      stream?.getTracks().forEach((t) => t.stop());
      const s = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          deviceId: id ? { exact: id } : undefined,
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 60 },
        },
      });
      onStream(s);
      setDeviceId(s.getVideoTracks()[0]?.getSettings().deviceId ?? id);
      await refreshDevices(); // labels are only available after permission is granted
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      onStream(null);
    }
  }

  function stop() {
    stream?.getTracks().forEach((t) => t.stop());
    onStream(null);
    onRecordEnabled(false);
  }

  useEffect(() => {
    if (videoRef.current) videoRef.current.srcObject = stream;
  }, [stream, videoRef]);

  const settings = stream?.getVideoTracks()[0]?.getSettings();

  return (
    <section className="panel camera">
      <header className="panel-head">
        <h2>Camera</h2>
        {recording && <span className="rec-dot">REC</span>}
      </header>

      <div className={`preview ${stream ? "" : "empty"}`}>
        <video ref={videoRef} autoPlay muted playsInline className={meta.preview_mirrored ? "mirrored" : ""} />
        {!stream && <p>Camera off. Video stays on this device unless you download a session.</p>}
      </div>

      <div className="row">
        {stream ? (
          <button onClick={stop}>Turn camera off</button>
        ) : (
          <button className="primary" onClick={() => start()}>Turn camera on</button>
        )}
        {devices.length > 1 && (
          <select
            value={deviceId}
            onChange={(e) => {
              setDeviceId(e.target.value);
              if (stream) start(e.target.value);
            }}
          >
            {devices.map((d, i) => (
              <option key={d.deviceId} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>
            ))}
          </select>
        )}
      </div>
      {settings && (
        <p className="muted small">
          {settings.width}×{settings.height} @ {Math.round(settings.frameRate ?? 0)} fps
        </p>
      )}
      {error && <p className="error">{error}</p>}

      <fieldset disabled={!stream}>
        <label className="check">
          <input type="checkbox" checked={recordEnabled} onChange={(e) => onRecordEnabled(e.target.checked)} />
          Record each quote for the training/test dataset
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={meta.preview_mirrored}
            onChange={(e) => onMeta({ ...meta, preview_mirrored: e.target.checked })}
          />
          Mirror preview (recording is never mirrored)
        </label>
        <label>
          Participant ID
          <input
            value={meta.participant_id}
            placeholder="e.g. p01"
            onChange={(e) => onMeta({ ...meta, participant_id: e.target.value.trim() })}
          />
        </label>
        <label>
          Camera placement
          <select
            value={meta.camera_placement}
            onChange={(e) => onMeta({ ...meta, camera_placement: e.target.value as SessionMeta["camera_placement"] })}
          >
            <option value="top-down">Top-down (above keyboard)</option>
            <option value="front">Front (laptop webcam)</option>
            <option value="side">Side</option>
            <option value="other">Other</option>
          </select>
        </label>
      </fieldset>
    </section>
  );
}
