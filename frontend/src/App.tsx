import { useEffect, useState, FormEvent } from "react";
import { Routes, Route, Navigate, Link, useNavigate, useParams } from "react-router-dom";
import { api, token } from "./api";
import { Analogs, Analyst, Portfolio, RealData, Risk, downloadPdf } from "./pages";

const pct = (n?: number) => (n == null ? "–" : `${Math.round(n * 100)}%`);
const tone = (d?: string) => /^launch/i.test(d ?? "") ? "bg-mint" : /reconsider|reposition/i.test(d ?? "") ? "bg-ink text-paper" : "bg-sun";
const shapes = ["", "", ""];

function Marquee({ text }: { text: string }) {
  const row = Array.from({ length: 8 }, (_, i) => <span key={i} className="display mx-6 text-2xl uppercase">✱ {text}</span>);
  return <div className="overflow-hidden border-y-2 border-ink bg-ink text-sun" aria-hidden><div className="flex w-max animate-marquee py-2">{row}{row}</div></div>;
}

function Auth({ onDone }: { onDone: () => void }) {
  const [reg, setReg] = useState(false), [f, setF] = useState({ name: "", email: "", password: "" }), [err, setErr] = useState(""), [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => { e.preventDefault(); setBusy(true); setErr("");
    try { const r = await api(reg ? "/auth/register" : "/auth/login", { body: reg ? f : { email: f.email, password: f.password } }); token.set(r.access_token); onDone(); }
    catch (x: any) { setErr(x.message); } finally { setBusy(false); } };
  return (<div className="min-h-screen bg-sun"><Marquee text="Know your launch odds before you ship" />
    <main className="mx-auto grid max-w-5xl items-center gap-10 px-5 py-14 md:grid-cols-2">
      <div><h1 className="text-6xl uppercase leading-[0.85] md:text-8xl">Will your launch hit its hurdle?</h1>
        <p className="mt-5 max-w-md text-lg font-medium">Turn a launch plan into a success probability, a risk-adjusted strategy and a pre-mortem.</p></div>
      <form onSubmit={submit} className={`card ${shapes[0]} space-y-4 shadow-hardlg`}>
        <h2 className="text-3xl">{reg ? "Create account" : "Sign in"}</h2>
        {reg && <div><label className="label" htmlFor="n">Name</label><input id="n" className="input" required value={f.name} onChange={e => setF({ ...f, name: e.target.value })} /></div>}
        <div><label className="label" htmlFor="e">Email</label><input id="e" type="email" className="input" required value={f.email} onChange={e => setF({ ...f, email: e.target.value })} /></div>
        <div><label className="label" htmlFor="p">Password</label><input id="p" type="password" minLength={8} className="input" required value={f.password} onChange={e => setF({ ...f, password: e.target.value })} /></div>
        {err && <p role="alert" className="border-2 border-ink bg-coral px-3 py-2 font-bold">{err}</p>}
        <button className="btn w-full" disabled={busy}>{busy ? "Working…" : reg ? "Create account" : "Sign in"}</button>
        <button type="button" className="font-bold underline" onClick={() => setReg(!reg)}>{reg ? "I already have an account" : "I need an account"}</button>
      </form></main></div>);
}

function Shell({ children, out }: { children: React.ReactNode; out: () => void }) {
  return (<div><header className="sticky top-0 z-10 border-b-2 border-ink bg-ink text-paper"><div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-3">
    <Link to="/" className="display text-2xl">LAUNCH/INTEL<span className="ml-2 inline-block animate-spin-slow text-sun">✱</span></Link><nav className="flex gap-5 font-mono text-sm font-bold uppercase tracking-widest"><Link to="/">Plans</Link><Link to="/portfolio">Portfolio</Link><Link to="/real">Real data</Link></nav><button className="btn-ghost text-ink" onClick={out}>Sign out</button></div></header>
    <Marquee text="Observed · Modelled · Assumed — every number is labelled" /><main className="mx-auto max-w-6xl px-5 py-10">{children}</main></div>);
}

function Dashboard() {
  const nav = useNavigate(); const [ps, setPs] = useState<any[] | null>(null), [name, setName] = useState(""), [err, setErr] = useState("");
  const load = () => api("/projects").then(setPs).catch(e => setErr(e.message));
  useEffect(() => { load(); }, []);
  const create = async (e: FormEvent) => { e.preventDefault(); try { const p = await api("/projects", { body: { name } }); nav(`/p/${p.id}`); } catch (x: any) { setErr(x.message); } };
  return (<div className="space-y-8"><div className="grid gap-5 md:grid-cols-3">
    <form onSubmit={create} className={`card md:col-span-1 bg-sun ${shapes[1]}`}><h2 className="text-2xl">New launch plan</h2>
      <label className="label mt-4" htmlFor="pn">Plan name</label><input id="pn" className="input" required value={name} onChange={e => setName(e.target.value)} placeholder="Masala oats, 200 g" />
      <button className="btn mt-4 w-full">Create plan</button></form>
    <div className={`card md:col-span-2 ${shapes[0]}`}><h1 className="text-4xl">Your launch plans</h1>
      <p className="mt-2 font-medium">{ps ? `${ps.length} plan${ps.length === 1 ? "" : "s"}. Open one to edit inputs and run the analysis.` : "Loading plans…"}</p></div></div>
    {err && <p role="alert" className="border-2 border-ink bg-coral px-3 py-2 font-bold">{err}</p>}
    {ps?.length === 0 && <p className="card font-bold">No plans yet. Name your first plan to get started.</p>}
    <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">{ps?.map((p, i) => (
      <Link key={p.id} to={`/p/${p.id}`} className={`card block transition hover:-translate-y-1 ${shapes[i % 3]}`}>
        <h3 className="text-2xl">{p.name}</h3><p className="mt-1 font-medium">{p.category ?? "Uncategorised"} · ₹{p.price}</p>
        <div className="mt-4 flex items-center gap-2">{p.last ? <><span className={`chip ${tone(p.last.decision)}`}>{p.last.decision}</span><span className="display text-3xl">{pct(p.last.p_hurdle)}</span></> : <span className="chip bg-white">Not analysed</span>}</div></Link>))}</div></div>);
}

function Field({ k, label, v, set, type = "number" }: any) {
  return <div><label className="label" htmlFor={k}>{label}</label><input id={k} type={type} step="any" className="input" value={v ?? ""} onChange={e => set(k, type === "number" ? Number(e.target.value) : e.target.value)} /></div>;
}

function Project() {
  const { id } = useParams(); const nav = useNavigate();
  const [p, setP] = useState<any>(null), [meta, setMeta] = useState<any>(null), [a, setA] = useState<any>(null), [w, setW] = useState<any>(null);
  const [busy, setBusy] = useState(""), [err, setErr] = useState(""), [msg, setMsg] = useState(""), [price, setPrice] = useState(0);
  const guard = (k: string, fn: () => Promise<void>) => async () => { setBusy(k); setErr(""); setMsg(""); try { await fn(); } catch (x: any) { setErr(x.message); } finally { setBusy(""); } };
  useEffect(() => { api(`/projects/${id}`).then(setP).catch(e => setErr(e.message)); api("/meta").then(setMeta).catch(() => {}); api(`/projects/${id}/latest`).then(setA).catch(() => {}); }, [id]);
  if (!p) return <p className="font-bold">{err || "Loading plan…"}</p>;
  const set = (k: string, v: any) => setP({ ...p, inputs: { ...p.inputs, [k]: v } });
  const save = guard("save", async () => { setP(await api(`/projects/${id}`, { method: "PUT", body: { name: p.name, inputs: p.inputs } })); setMsg("Saved"); });
  const run = guard("run", async () => { await api(`/projects/${id}`, { method: "PUT", body: { name: p.name, inputs: p.inputs } }); setA(await api(`/projects/${id}/assess`, { body: { n_sims: 2000 } })); setMsg("Analysis complete"); });
  const whatif = guard("w", async () => setW(await api(`/projects/${id}/whatif`, { body: { price_pct: price } })));
  const del = async () => { if (window.confirm("Delete this plan and its history?")) { await api(`/projects/${id}`, { method: "DELETE" }); nav("/"); } };
  const scores = a?.readiness?.scores ? Object.entries(a.readiness.scores) : [];
  return (<div className="grid gap-6 lg:grid-cols-5">
    <section className={`card h-fit lg:col-span-2 space-y-4 ${shapes[1]}`}><h1 className="text-3xl">Plan inputs</h1>
      <div><label className="label" htmlFor="nm">Plan name</label><input id="nm" className="input" value={p.name} onChange={e => setP({ ...p, name: e.target.value })} /></div>
      <Field k="product_name" label="Product name" type="text" v={p.inputs.product_name} set={set} />
      <div><label className="label" htmlFor="cat">Category</label><select id="cat" className="input" value={p.inputs.category} onChange={e => set("category", e.target.value)}>{(meta?.categories ?? [p.inputs.category]).map((c: string) => <option key={c}>{c}</option>)}</select></div>
      <div className="grid grid-cols-2 gap-3"><Field k="price" label="Shelf price (₹)" v={p.inputs.price} set={set} /><Field k="mfg_cost" label="Mfg cost / unit (₹)" v={p.inputs.mfg_cost} set={set} /></div>
      {err && <p role="alert" className="border-2 border-ink bg-coral px-3 py-2 font-bold">{err}</p>}{msg && <p role="status" className="border-2 border-ink bg-mint px-3 py-2 font-bold">{msg}</p>}
      <div className="flex flex-wrap gap-3"><button className="btn-ghost" onClick={save} disabled={!!busy}>{busy === "save" ? "Saving…" : "Save plan"}</button>
        <button className="btn" onClick={run} disabled={!!busy}>{busy === "run" ? "Running 2,000 simulations…" : "Run analysis"}</button><button className="btn-ghost bg-coral" onClick={del}>Delete</button></div></section>
    <section className="space-y-6 lg:col-span-3">{!a ? <div className={`card bg-sun ${shapes[0]}`}><h2 className="text-3xl">No analysis yet</h2><p className="mt-2 font-medium">Press Run analysis to see the probability your launch clears its hurdle.</p></div> : <>
      <div className={`card shadow-hardlg ${shapes[0]} ${tone(a.decision?.decision)}`}><p className="font-bold">Probability of clearing the hurdle{a.stale && " (plan changed since this run)"}</p>
        <p className="display text-[7rem] leading-[0.8] md:text-[10rem]">{pct(a.p_hurdle)}</p><p className="mt-3 text-xl font-bold">{a.decision?.decision}</p><p className="font-medium">{a.decision?.rationale}</p></div>
      <div className="grid gap-5 sm:grid-cols-3">{[["Readiness", a.readiness?.index != null ? `${Math.round(a.readiness.index)}` : "–", a.readiness?.grade], ["Chance of loss", pct(a.tail_risk?.p_loss), "tail risk"], ["Break-even", a.breakeven?.break_even_week_base != null ? `wk ${a.breakeven.break_even_week_base}` : "–", "base case"]].map(([t, v, s], i) =>
        <div key={t as string} className={`card ${shapes[(i + 1) % 3]}`}><p className="font-bold">{t}</p><p className="display text-4xl">{v}</p><p className="font-medium">{s}</p></div>)}</div>
      {scores.length > 0 && <div className="card"><h2 className="mb-3 text-2xl">Readiness by area</h2><div className="space-y-2">{scores.map(([k, v]: any) => <div key={k}><div className="flex justify-between font-bold"><span>{k.replace(/_/g, " ")}</span><span>{Math.round(v)}</span></div><div className="h-4 border-2 border-ink bg-white"><div className="h-full bg-sun" style={{ width: `${Math.min(100, Math.max(0, v))}%` }} /></div></div>)}</div></div>}
      {a.recommendations?.length > 0 && <div className="card"><h2 className="mb-3 text-2xl">What to change</h2><ul className="space-y-3">{a.recommendations.slice(0, 5).map((r: any, i: number) => <li key={i} className="border-2 border-ink bg-paper p-3"><b>{r.action}</b><p className="font-medium">{r.reason}</p></li>)}</ul></div>}
      <div className="flex flex-wrap gap-3"><Link className="btn" to={`/p/${id}/risk`}>Risk lab</Link><Link className="btn-ghost" to={`/p/${id}/analogs`}>Analogs</Link><Link className="btn-ghost" to={`/p/${id}/analyst`}>AI analyst</Link><button className="btn-ghost" onClick={guard("pdf", () => downloadPdf(id!))}>{busy === "pdf" ? "Building…" : "PDF report"}</button></div>
      <div className={`card ${shapes[2]}`}><h2 className="text-2xl">What if the price moves?</h2><label className="label mt-3" htmlFor="pp">Price change: {price > 0 ? "+" : ""}{price}%</label>
        <input id="pp" type="range" min={-30} max={50} value={price} onChange={e => setPrice(Number(e.target.value))} className="w-full accent-black" />
        <button className="btn mt-3" onClick={whatif} disabled={!!busy}>{busy === "w" ? "Calculating…" : "Test this price"}</button>
        {w && <p className="mt-3 font-bold" role="status">Probability {pct(w.base.p_hurdle)} → {pct(w.scenario.p_hurdle)} · 6-month units {Math.round(w.base.units_6m).toLocaleString("en-IN")} → {Math.round(w.scenario.units_6m).toLocaleString("en-IN")}</p>}</div></>}</section></div>);
}

export default function App() {
  const [ok, setOk] = useState<boolean | null>(token.get() ? null : false);
  useEffect(() => { if (token.get()) api("/auth/me").then(() => setOk(true)).catch(() => { token.clear(); setOk(false); }); }, []);
  if (ok === null) return <p className="p-10 font-bold">Loading…</p>;
  if (!ok) return <Auth onDone={() => setOk(true)} />;
  return (<Shell out={() => { token.clear(); setOk(false); }}><Routes><Route path="/" element={<Dashboard />} /><Route path="/p/:id" element={<Project />} /><Route path="/p/:id/risk" element={<Risk />} /><Route path="/p/:id/analogs" element={<Analogs />} /><Route path="/p/:id/analyst" element={<Analyst />} /><Route path="/portfolio" element={<Portfolio />} /><Route path="/real" element={<RealData />} /><Route path="*" element={<Navigate to="/" />} /></Routes></Shell>);
}
