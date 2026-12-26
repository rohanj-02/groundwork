// Talking to `gaitcoach serve`. Every function takes fetch as a parameter so tests need no network.

const KMH = 1 / 3.6, MPH = 0.44704, INCH = 2.54;

export function paramsFrom({ speed, unit = "km/h", height, hunit = "cm", fps } = {}) {
  const q = new URLSearchParams();
  const s = parseFloat(speed);
  if (s > 0) q.set("speed", (unit === "km/h" ? s * KMH : unit === "mph" ? s * MPH : s).toFixed(3));
  const h = parseFloat(height);
  if (h > 0) q.set("height", (hunit === "in" ? h * INCH : h).toFixed(1));
  const f = parseFloat(fps);
  if (f > 0) q.set("fps", String(f));
  return q;
}

export function jobFromHash(hash) {
  const m = /^#job=([a-f0-9]+)$/.exec(hash || "");
  return m ? m[1] : null;
}

export async function startJob(url, body, fetchImpl = fetch) {
  let r;
  try {
    r = await fetchImpl(url, { method: "POST", body });
  } catch {
    throw new Error("Could not reach the gaitcoach server.");
  }
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || "The server refused the request.");
  return j.job;
}

const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

export async function pollJob(id, { fetchImpl = fetch, onStage = () => {}, delayMs = 700 } = {}) {
  for (;;) {
    let r;
    try {
      r = await fetchImpl(`/api/jobs/${id}`);
    } catch {
      throw new Error("Lost contact with the gaitcoach server.");
    }
    if (r.status === 404) {
      throw new Error("This analysis is no longer available: the server may have been restarted before it finished. Run it again.");
    }
    const j = await r.json();
    if (j.status === "done") return j;
    if (j.status === "error") throw new Error(j.error);
    onStage(j.stage || "Working");
    await sleep(delayMs);
  }
}

export async function fetchPose(id, fetchImpl = fetch) {
  const r = await fetchImpl(`/api/jobs/${id}/pose`);
  if (r.status === 404) return null;
  if (!r.ok) throw new Error("The body tracking for this analysis could not be loaded.");
  return r.json();
}

export async function fetchSamples(fetchImpl = fetch) {
  const r = await fetchImpl("/api/samples");
  return r.ok ? r.json() : { samples: [], llm: null };
}
