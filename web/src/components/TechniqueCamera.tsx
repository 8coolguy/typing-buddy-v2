import { useEffect, useState, type RefObject } from "react";
import type { HandModel } from "../lib/handModel";
import { type TechniqueSummary, describeMiss } from "../lib/technique";

/**
 * Small camera panel for the Learn page. The textbook score needs three things: the camera on, the
 * fingertip model loaded, and a keyboard map (Keyboard tab) so the model knows where each key is.
 */
export function TechniqueCamera({ videoRef, stream, onStream, mirrored, onMirrored, model, modelError, mappedKeys, live }: {
  videoRef: RefObject<HTMLVideoElement | null>;
  stream: MediaStream | null;
  onStream: (s: MediaStream | null) => void;
  mirrored: boolean;
  onMirrored: (m: boolean) => void;
  model: HandModel | null;
  modelError: string;
  mappedKeys: number;
  live: TechniqueSummary | null;
}) {
  const [error, setError] = useState("");

  useEffect(() => {
    if (videoRef.current) videoRef.current.srcObject = stream;
  }, [stream, videoRef]);

  async function start() {
    setError("");
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setError("The camera only works on localhost or https.");
      return;
    }
    try {
      onStream(await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
      }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  const ready = Boolean(stream && model && mappedKeys >= 10);

  return (
    <div className="tech-cam">
      <div className={`tech-preview ${stream ? "" : "empty"}`}>
        <video ref={videoRef} autoPlay muted playsInline className={mirrored ? "mirrored" : ""} />
        {!stream && <button className="primary" onClick={start}>Turn camera on</button>}
      </div>
      <ul className="tech-checks small">
        <li className={stream ? "ok" : ""}>{stream ? "✓" : "○"} Camera</li>
        <li className={model ? "ok" : ""}>{model ? "✓" : "○"} Fingertip model{stream && !model && !modelError ? " (loading…)" : ""}</li>
        <li className={mappedKeys >= 10 ? "ok" : ""}>
          {mappedKeys >= 10 ? "✓" : "○"} Keyboard map {mappedKeys >= 10 ? `(${mappedKeys} keys)` : <a href="#/keyboard">(map your keys)</a>}
        </li>
      </ul>
      {stream && (
        <div className="row small">
          <label className="check"><input type="checkbox" checked={mirrored} onChange={(e) => onMirrored(e.target.checked)} /> mirror</label>
          <button className="chip" onClick={() => { stream.getTracks().forEach((t) => t.stop()); onStream(null); }}>Camera off</button>
        </div>
      )}
      {live && (
        <p className="small tech-live">
          Textbook {live.score != null ? <b>{live.score}%</b> : "–"} <span className="muted">· {live.seen} seen{live.pending ? `, ${live.pending} queued` : ""}</span>
          {live.lastMiss && <><br /><span className="bad-text">{describeMiss(live.lastMiss)}</span></>}
        </p>
      )}
      {!ready && stream && <p className="muted small">Textbook score is off until all three are ready.</p>}
      {(error || modelError) && <p className="error small">{error || modelError}</p>}
    </div>
  );
}
