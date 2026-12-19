import { useMemo, useRef } from "react";
import { keyPitch } from "../lib/handPose";
import { type KeyboardMap, scaledPositions } from "../lib/keyboardMap";

export type PlaceMode = "add" | "anchor" | "move";

type Props = {
  video: HTMLVideoElement | null;
  /** Bumped by the parent when the video's size becomes known. */
  videoSize: number;
  map: KeyboardMap | null;
  code: string;
  label: string;
  mirrored: boolean;
  /**
   * Clicks on the video: a plain click marks a key that isn't mapped yet, Shift+click re-aligns the map
   * (the whole keyboard, or that half, follows), Alt+click moves just this key.
   */
  onPlace?: (x: number, y: number, how: PlaceMode) => void;
};

/**
 * Where to look for the current key press: the rest of the frame is dimmed, the area around the key
 * (about a hand's reach) stays clear, and the key itself glows with its name next to it.
 * Drawn in video pixels with the same letterboxing as the <video> (object-fit: contain).
 */
export function KeySpotlight({ video, videoSize, map, code, label, mirrored, onPlace }: Props) {
  const svgRef = useRef<SVGSVGElement>(null);
  const w = video?.videoWidth ?? 0;
  const h = video?.videoHeight ?? 0;

  const spots = useMemo(() => {
    void videoSize; // re-read the size when the video reports it
    if (!map || !w || !h) return { pts: [], pitch: 0 };
    const all = map.keys.map((k) => [k.x * (w / map.frame_size[0]), k.y * (h / map.frame_size[1])]);
    const pitch = all.length >= 2 ? keyPitch(all) : w * 0.035;
    const pts = scaledPositions(map, code, w, h).map((p) => ({ x: mirrored ? w - p.x : p.x, y: p.y }));
    return { pts, pitch: pitch > 0 ? pitch : w * 0.035 };
  }, [map, code, w, h, mirrored, videoSize]);

  if (!w || !h) return null;
  const { pts, pitch } = spots;
  const keyR = pitch * 0.6;
  const reachR = pitch * 3.2; // roughly the fingers' reach around the key
  const font = Math.max(pitch * 0.7, w * 0.022);
  const tagW = font * Math.max(1.8, label.length * 0.65 + 1);

  function onClick(e: React.MouseEvent<SVGSVGElement>) {
    const svg = svgRef.current;
    const ctm = svg?.getScreenCTM();
    if (!svg || !ctm || !onPlace) return;
    const how: PlaceMode | null = !pts.length ? "add" : e.shiftKey ? "anchor" : e.altKey ? "move" : null;
    if (!how) return;
    e.preventDefault();
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
    if (p.x < 0 || p.y < 0 || p.x > w || p.y > h) return;
    onPlace(mirrored ? w - p.x : p.x, p.y, how);
  }

  return (
    <svg
      ref={svgRef}
      className={`spotlight ${onPlace ? "placeable" : ""} ${onPlace && !pts.length ? "needs-key" : ""}`}
      viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio="xMidYMid meet"
      onClick={onClick}
    >
      <defs>
        <radialGradient id="spot-hole">
          <stop offset="0.6" stopColor="#000" />
          <stop offset="1" stopColor="#fff" />
        </radialGradient>
        <radialGradient id="spot-key">
          <stop offset="0" stopColor="#ffd34d" stopOpacity="0.55" />
          <stop offset="0.7" stopColor="#ffd34d" stopOpacity="0.3" />
          <stop offset="1" stopColor="#ffd34d" stopOpacity="0" />
        </radialGradient>
        <mask id="spot-mask">
          <rect width={w} height={h} fill="#fff" />
          {pts.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r={reachR} fill="url(#spot-hole)" />)}
        </mask>
      </defs>
      {pts.length > 0 && <rect width={w} height={h} fill="#000" opacity="0.45" mask="url(#spot-mask)" />}
      {pts.map((p, i) => (
        <g key={i}>
          <circle cx={p.x} cy={p.y} r={keyR * 1.6} fill="url(#spot-key)" />
          <circle className="spot-ring" cx={p.x} cy={p.y} r={keyR} fill="none" stroke="#ffd34d" strokeWidth={Math.max(2, pitch * 0.06)} />
          <g transform={`translate(${p.x} ${Math.max(font * 1.2, p.y - keyR - font * 0.9)})`}>
            <rect x={-tagW / 2} y={-font * 0.75} width={tagW} height={font * 1.3} rx={font * 0.3} fill="rgba(0,0,0,0.75)" stroke="#ffd34d" strokeWidth={Math.max(1.5, pitch * 0.03)} />
            <text textAnchor="middle" dominantBaseline="central" y={-font * 0.1} fontSize={font} fontWeight="700" fill="#ffd34d">{label}</text>
          </g>
        </g>
      ))}
    </svg>
  );
}
