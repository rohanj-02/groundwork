import { useState } from "react";

const FREE = "or drop one here. It stays on this computer.";

/** The left panel: a clip (upload or sample), optional speed and height, and the filming checklist. */
export default function Controls({ samples, busy, onUpload, onSample }) {
  const [file, setFile] = useState(null);
  const [over, setOver] = useState(false);
  const [form, setForm] = useState({ speed: "", unit: "km/h", height: "", hunit: "cm", fps: "" });
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });
  const dropProps = {
    onDragEnter: (e) => { e.preventDefault(); setOver(true); },
    onDragOver: (e) => { e.preventDefault(); setOver(true); },
    onDragLeave: (e) => { e.preventDefault(); setOver(false); },
    onDrop: (e) => { e.preventDefault(); setOver(false); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); },
  };
  return (
    <aside className="panel">
      <div className="box">
        <h2>Analyse a clip</h2>
        <label className={`drop${over ? " over" : ""}`} {...dropProps}>
          <input type="file" accept="video/*,.mov,.mp4,.m4v,.webm,.mkv,.avi" onChange={(e) => setFile(e.target.files[0] || null)} />
          <strong>{file ? file.name : "Choose a video"}</strong>
          <small>{file ? `${(file.size / 1e6).toFixed(1)} MB` : FREE}</small>
        </label>
        <div className="fields">
          <label className="field">Treadmill speed (optional)
            <span className="in"><input type="number" inputMode="decimal" step="0.1" min="0" placeholder="10.0" value={form.speed} onChange={set("speed")} />
              <select aria-label="Speed unit" value={form.unit} onChange={set("unit")}><option>km/h</option><option>mph</option><option>m/s</option></select></span>
          </label>
          <label className="field">Your height (optional)
            <span className="in"><input type="number" inputMode="decimal" step="1" min="0" placeholder="175" value={form.height} onChange={set("height")} />
              <select aria-label="Height unit" value={form.hunit} onChange={set("hunit")}><option>cm</option><option>in</option></select></span>
          </label>
        </div>
        <p className="hint">With speed and height the clip is compared with runners at your pace. Without them speed is estimated from the video and the result is stated more cautiously.</p>
        <details style={{ marginTop: 10 }}><summary>Slow-motion clip?</summary>
          <label className="field" style={{ marginTop: 8 }}>Real capture rate (frames per second)
            <span className="in"><input type="number" inputMode="decimal" placeholder="for example 240" value={form.fps} onChange={set("fps")} /></span></label>
        </details>
        <button type="button" className="go" disabled={!file || busy} onClick={() => onUpload(file, form)}>Analyse</button>
      </div>
      {samples.length > 0 && (
        <div className="box">
          <h2>Or try a sample clip</h2>
          <div className="samples">
            {samples.map((s) => (
              <button key={s} type="button" className="sample" disabled={busy} onClick={() => onSample(s, form)}>{s.replace(/\.[^.]+$/, "")}</button>
            ))}
          </div>
          <p className="hint">Public research footage (Arellano et al. 2015, CC BY).</p>
        </div>
      )}
      <div className="box">
        <h2>Filming checklist</h2>
        <ul className="check">
          <li>Camera level, at hip height, directly side-on to the treadmill</li>
          <li>Whole body in frame, from head to feet</li>
          <li>10 seconds or more at a steady speed</li>
          <li>60 frames per second or more if the phone allows</li>
          <li>Good light, nobody walking in front</li>
        </ul>
      </div>
    </aside>
  );
}
