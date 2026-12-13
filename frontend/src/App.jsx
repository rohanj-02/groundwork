import { useCallback, useEffect, useState } from "react";
import Controls from "./components/Controls.jsx";
import Report from "./components/Report.jsx";
import { fetchPose, fetchSamples, jobFromHash, paramsFrom, pollJob, startJob } from "./api.js";

function Welcome() {
  return (
    <div className="welcome">
      <div>
        <h2>Are you landing too far in front of yourself?</h2>
        <p>Choose a side-view treadmill clip. The report shows where your foot lands relative to your hips, how your shin is angled just after landing, and how both compare with treadmill runners at the same speed, with a 3D replay of your run. If the clip is not good enough to tell, it says so instead of guessing.</p>
      </div>
      <svg viewBox="0 0 240 260" role="img" aria-label="Diagram: a vertical line through the hip, and the horizontal distance from that line to the ankle of the landing foot">
        <line x1="104" y1="40" x2="104" y2="236" stroke="var(--muted)" strokeDasharray="4 4" />
        <g stroke="var(--ink)" strokeWidth="5" strokeLinecap="round" fill="none">
          <circle cx="118" cy="26" r="11" strokeWidth="4" />
          <path d="M112 42 L104 110" /><path d="M110 56 L132 84 L150 74" /><path d="M110 56 L88 86 L72 78" opacity=".45" />
          <path d="M104 110 L80 164 L48 196 L34 202" opacity=".45" />
        </g>
        <g stroke="var(--left)" strokeWidth="5" strokeLinecap="round" fill="none"><path d="M104 110 L138 164 L158 222 L180 216" /></g>
        <circle cx="158" cy="222" r="5" fill="var(--left)" />
        <line x1="20" y1="232" x2="220" y2="232" stroke="var(--line)" strokeWidth="3" />
        <g stroke="var(--lane)" strokeWidth="3"><line x1="104" y1="246" x2="158" y2="246" /><path d="M152 241 L158 246 L152 251" fill="none" /></g>
      </svg>
    </div>
  );
}

export default function App() {
  const [samples, setSamples] = useState([]);
  const [state, setState] = useState({ kind: "idle" });

  const follow = useCallback(async (job) => {
    setState({ kind: "busy", stage: "Working" });
    try {
      const j = await pollJob(job, { onStage: (stage) => setState({ kind: "busy", stage }) });
      const pose = await fetchPose(job).catch(() => null);
      setState({ kind: "report", job, findings: j.findings, pose });
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (e) {
      if (/no longer available/.test(e.message)) history.replaceState(null, "", location.pathname);
      setState({ kind: "error", message: e.message });
    }
  }, []);

  const start = useCallback(async (url, body) => {
    setState({ kind: "busy", stage: body ? "Uploading" : "Starting" });
    try {
      const job = await startJob(url, body);
      history.replaceState(null, "", `#job=${job}`);
      await follow(job);
    } catch (e) {
      setState({ kind: "error", message: e.message });
    }
  }, [follow]);

  useEffect(() => {
    fetchSamples().then((j) => setSamples(j.samples || [])).catch(() => {});
    const job = jobFromHash(location.hash);
    if (job) follow(job);
  }, [follow]);

  const busy = state.kind === "busy";
  return (
    <>
      <header className="top">
        <h1>groundwork</h1>
        <p>Running form from one treadmill video, measured against real runners, with sources.</p>
      </header>
      <main className="layout">
        <Controls samples={samples} busy={busy}
          onUpload={(file, form) => { const q = paramsFrom(form); q.set("name", file.name); start(`/api/analyze?${q}`, file); }}
          onSample={(clip, form) => { const q = paramsFrom(form); q.set("clip", clip); start(`/api/analyze_sample?${q}`); }} />
        <div>
          {state.kind === "idle" && <Welcome />}
          {busy && <div className="busy" role="status"><b>{state.stage}</b><div className="bar"><i /></div>
            <div className="hint">A 10 second clip takes roughly 5 to 15 seconds.</div></div>}
          {state.kind === "error" && <div className="verdict tone-likely"><div className="kicker">Something went wrong</div><p className="summary">{state.message}</p></div>}
          {state.kind === "report" && <Report f={state.findings} job={state.job} pose={state.pose} />}
        </div>
      </main>
    </>
  );
}
