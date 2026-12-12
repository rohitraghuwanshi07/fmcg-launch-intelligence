const K = "li_token";
export const token = { get: () => localStorage.getItem(K), set: (t: string) => localStorage.setItem(K, t), clear: () => localStorage.removeItem(K) };
export async function api<T = any>(path: string, opts: { method?: string; body?: unknown } = {}): Promise<T> {
  const r = await fetch("/api" + path, { method: opts.method ?? (opts.body ? "POST" : "GET"),
    headers: { "Content-Type": "application/json", ...(token.get() ? { Authorization: `Bearer ${token.get()}` } : {}) },
    body: opts.body ? JSON.stringify(opts.body) : undefined });
  if (r.status === 401 && path.startsWith("/auth/me")) token.clear();
  if (!r.ok) { const j = await r.json().catch(() => ({})); const d = j.detail; throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x: any) => x.msg).join("; ") : `Request failed (${r.status})`); }
  return r.status === 204 ? (undefined as T) : r.json();
}
