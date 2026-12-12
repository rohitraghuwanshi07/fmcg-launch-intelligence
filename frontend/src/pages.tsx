import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Area, AreaChart, Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, token } from "./api";

export const inr = (n?: number | null) => (n == null ? "–" : `₹${Math.round(n).toLocaleString("en-IN")}`);
const shapes = ["", "", ""];
const Err = ({ m }: { m: string }) => (m ? <p role="alert" className="border-2 border-ink bg-coral px-3 py-2 font-bold">{m}</p> : null);

export function useJob(pid: string | undefined, kind: string, params: object) {
  const [job, setJob] = useState<any>(null), [err, setErr] = useState(""), t = useRef<number>();
  const poll = (id: string) => api(`/jobs/${id}`).then(j => { setJob(j); if (j.status === "queued" || j.status === "running") t.current = window.setTimeout(() => poll(id), 1200); }).catch(e => setErr(e.message));
  useEffect(() => () => clearTimeout(t.current), []);
  const start = async () => { setErr(""); setJob({ status: "queued" }); try { poll((await api(`/projects/${pid}/jobs`, { body: { kind, params } })).id); } catch (e: any) { setErr(e.message); setJob(null); } };
  return { job, err, start, busy: job && (job.status === "queued" || job.status === "running") };
}

function JobCard({ pid, kind, title, blurb, params, children, shape = 0 }: any) {
  const { job, err, start, busy } = useJob(pid, kind, params);
  return (<div className={`card ${shapes[shape]}`}><h2 className="text-2xl">{title}</h2><p className="mb-3 font-medium">{blurb}</p>
    <button className="btn" onClick={start} disabled={busy}>{busy ? "Running…" : "Run"}</button><div className="mt-3 space-y-2"><Err m={err || (job?.status === "failed" ? job.error : "")} />
      {busy && <p role="status" className="font-bold">Working in the background — this can take up to a minute.</p>}{job?.status === "done" && children(job.result)}</div></div>);
}

export function Risk() {
  const { id } = useParams();
  return (<div className="space-y-6"><Link to={`/p/${id}`} className="btn-ghost">← Back to plan</Link><h1 className="text-4xl">Risk lab</h1>
    <div className="grid gap-6 md:grid-cols-2">
      <JobCard pid={id} kind="red_team" title="Red team" blurb="Finds the most plausible combination of shocks that sinks the launch." params={{ threshold: 0.5 }}>
        {(r: any) => <><p className="chip bg-sun">{r.found ? r.verdict : "Robust"}</p><p className="mt-2 font-medium">{r.pre_mortem}</p></>}</JobCard>
      <JobCard pid={id} kind="optimize" shape={1} title="Strategy optimiser" blurb="Searches price, marketing, discount and stock for the best risk-adjusted plan." params={{ lam: 0.5 }}>
        {(r: any) => <table className="w-full text-left font-medium"><thead><tr><th></th><th>Current</th><th>Optimised</th></tr></thead><tbody>
          {[["Price", "price"], ["P(hurdle)", "p_hurdle"], ["Expected profit", "expected_profit"], ["Marketing", "marketing_spend"]].map(([l, k]) => <tr key={k} className="border-t-2 border-ink"><td className="font-bold">{l}</td>
            {[r.current, r.optimised].map((o: any, i: number) => <td key={i}>{k === "p_hurdle" ? `${Math.round(o[k] * 100)}%` : k === "price" ? o[k].toFixed(1) : inr(o[k])}</td>)}</tr>)}</tbody></table>}</JobCard>
      <JobCard pid={id} kind="pilot" shape={2} title="Pilot planner" blurb="Compares ways of allocating a regional pilot (uniform, ε-greedy, Thompson)." params={{ rounds: 12 }}>
        {(r: any) => <ul className="space-y-1 font-medium">{Object.entries(r.policies).map(([k, v]: any) => <li key={k} className="flex justify-between border-b-2 border-ink"><b>{k}</b><span>{Object.entries(v).filter(([, x]) => typeof x === "number").slice(0, 1).map(([a, x]: any) => `${a.replace(/_/g, " ")}: ${(+x).toFixed(2)}`)}</span></li>)}</ul>}</JobCard>
      <JobCard pid={id} kind="sobol" title="Sobol drivers" blurb="Which assumptions drive the uncertainty in profit." params={{ n: 32 }}>
        {(r: any) => <ResponsiveContainer width="100%" height={220}><BarChart data={r.indices} layout="vertical" margin={{ left: 40 }}><XAxis type="number" domain={[0, 1]} /><YAxis type="category" dataKey="driver" width={110} />
          <Tooltip /><Bar dataKey="ST" fill="#FF4D00" stroke="#111" strokeWidth={2} name="Total effect" /></BarChart></ResponsiveContainer>}</JobCard></div></div>);
}

export function Analogs() {
  const { id } = useParams(); const [d, setD] = useState<any>(null), [e, setE] = useState("");
  useEffect(() => { api(`/projects/${id}/analogs?k=5`).then(setD).catch(x => setE(x.message)); }, [id]);
  return (<div className="space-y-6"><Link to={`/p/${id}`} className="btn-ghost">← Back to plan</Link><h1 className="text-4xl">Look-alike launches</h1><Err m={e} />
    {!d && !e && <p className="font-bold">Finding analogs…</p>}{d && !d.available && <p className="card font-bold">No launch history in this dataset.</p>}
    {d?.available && <><div className={`card bg-sun ${shapes[0]}`}><p className="font-bold">Agreement with the model forecast</p><p className="display text-5xl">{d.ensemble.agreement}</p>
      {d.ensemble.gap_pct != null && <p className="font-medium">Model is {d.ensemble.gap_pct.toFixed(0)}% vs. the analog average (26-week units).</p>}</div>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">{d.analogs.map((a: any, i: number) => <div key={a.product_id} className={`card ${shapes[i % 3]}`}><h3 className="text-xl">{a.name ?? a.product_id}</h3>
        <p className="font-medium">{a.category} · {a.positioning}</p><p className="mt-1 font-bold">Weight {(a.weight * 100).toFixed(0)}%</p></div>)}</div></>}</div>);
}

export function Analyst() {
  const { id } = useParams(); const [q, setQ] = useState("What is the downside risk?"), [r, setR] = useState<any>(null), [busy, setB] = useState(false), [e, setE] = useState("");
  const ask = async () => { setB(true); setE(""); try { setR(await api(`/projects/${id}/ask`, { body: { question: q } })); } catch (x: any) { setE(x.message); } finally { setB(false); } };
  return (<div className="space-y-6"><Link to={`/p/${id}`} className="btn-ghost">← Back to plan</Link><h1 className="text-4xl">AI analyst</h1>
    <div className={`card ${shapes[1]}`}><label className="label" htmlFor="q">Ask about this launch</label><input id="q" className="input" value={q} onChange={x => setQ(x.target.value)} onKeyDown={x => x.key === "Enter" && ask()} />
      <button className="btn mt-3" onClick={ask} disabled={busy}>{busy ? "Thinking…" : "Ask"}</button></div><Err m={e} />
    {r && <><div className="card bg-sun"><p className="whitespace-pre-line font-medium">{r.answer.text}</p><p className="mt-3 flex flex-wrap gap-2"><span className="chip bg-white">{r.answer.source}</span>
      <span className={`chip ${r.answer.check.grounded ? "bg-mint" : "bg-coral"}`}>{r.answer.check.grounded ? "Numbers verified" : "Unverified numbers"}</span></p></div>
      <div className="card"><h2 className="mb-2 text-2xl">Brief</h2><p className="whitespace-pre-line font-medium">{r.brief}</p></div></>}</div>);
}

export function Portfolio() {
  const [d, setD] = useState<any>(null), [e, setE] = useState("");
  useEffect(() => { api("/analytics/overview").then(setD).catch(x => setE(x.message)); }, []);
  if (e) return <Err m={e} />; if (!d) return <p className="font-bold">Loading portfolio…</p>;
  const k = d.kpis;
  return (<div className="space-y-6"><h1 className="text-4xl">Market portfolio</h1><div className="grid gap-4 sm:grid-cols-4">
    {[["Revenue", inr(k.revenue)], ["Units", Math.round(k.units).toLocaleString("en-IN")], ["Products", k.products], ["Stores", k.stores]].map(([t, v], i) => <div key={t as string} className={`card ${shapes[i % 3]}`}><p className="font-bold">{t}</p><p className="display text-3xl">{v}</p></div>)}</div>
    <div className="card"><h2 className="mb-2 text-2xl">Monthly revenue</h2><ResponsiveContainer width="100%" height={260}><AreaChart data={d.monthly}><CartesianGrid stroke="#11111133" /><XAxis dataKey="month" tickFormatter={(v: string) => v.slice(0, 7)} /><YAxis tickFormatter={(v: number) => `${(v / 1e5).toFixed(0)}L`} /><Tooltip formatter={(v: number) => inr(v)} /><Area dataKey="revenue" fill="#FF4D00" stroke="#111" strokeWidth={2} /></AreaChart></ResponsiveContainer></div>
    <div className="card"><h2 className="mb-2 text-2xl">Revenue by category</h2><ResponsiveContainer width="100%" height={260}><BarChart data={d.categories}><XAxis dataKey="category" /><YAxis tickFormatter={(v: number) => `${(v / 1e5).toFixed(0)}L`} /><Tooltip formatter={(v: number) => inr(v)} /><Bar dataKey="revenue" fill="#C8F54A" stroke="#111" strokeWidth={2} /></BarChart></ResponsiveContainer></div></div>);
}

export function RealData() {
  const [el, setEl] = useState<any>(null), [bm, setBm] = useState<any>(null), [e, setE] = useState("");
  useEffect(() => { api("/real/elasticities").then(setEl).catch(x => setE(x.message)); api("/real/benchmark").then(setBm).catch(() => {}); }, []);
  const rows = el ? Object.entries(el.datasets).map(([k, v]: any) => ({ name: k, elasticity: v.elasticity })) : [];
  return (<div className="space-y-6"><h1 className="text-4xl">Real-data evidence</h1><Err m={e} />
    <div className="card"><h2 className="text-2xl">Price elasticity from real scanner panels</h2><p className="mb-2 font-medium">More negative = shoppers react more strongly to price.</p>
      <ResponsiveContainer width="100%" height={260}><BarChart data={rows}><XAxis dataKey="name" /><YAxis /><Tooltip /><Bar dataKey="elasticity" fill="#0A0A0A" stroke="#111" strokeWidth={2} /></BarChart></ResponsiveContainer></div>
    {bm && <div className={`card ${shapes[2]}`}><h2 className="text-2xl">Forecast benchmark</h2><p className="font-medium">{bm.n_series} retail series; global GBM vs seasonal-naive error (WAPE, lower is better).</p>
      <table className="mt-2 w-full text-left font-medium"><thead><tr><th>Horizon</th><th>GBM</th><th>Seasonal naive</th></tr></thead><tbody>{bm.by_horizon.filter((r: any) => [1, 3, 6, 12].includes(r.h)).map((r: any) =>
        <tr key={r.h} className="border-t-2 border-ink"><td>{r.h} mo</td><td>{(r["GBM (global)|WAPE"] * 100).toFixed(1)}%</td><td>{(r["Seasonal naive|WAPE"] * 100).toFixed(1)}%</td></tr>)}</tbody></table></div>}</div>);
}

export async function downloadPdf(id: string, kind = "executive") {
  const r = await fetch(`/api/projects/${id}/report.pdf?kind=${kind}`, { headers: { Authorization: `Bearer ${token.get()}` } });
  if (!r.ok) throw new Error("Could not build the report.");
  const a = document.createElement("a"); a.href = URL.createObjectURL(await r.blob()); a.download = `launch-${id}-${kind}.pdf`; a.click(); URL.revokeObjectURL(a.href);
}
