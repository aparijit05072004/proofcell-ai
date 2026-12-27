// The ProofCell engine in the browser: rules, features, XGBoost with exact SHAP values, BM25, masking, hash chain.
// Each function mirrors a Python module (named above it). engine.test.mjs checks them against recorded Python results.

// ---- core/money.py: exact decimals as BigInt with 8 places, never floats
const ONE = 100000000n;
export const dec = (text) => {
  const m = /^\s*([-+]?)(\d*)(?:\.(\d+))?\s*$/.exec(String(text ?? "").replace(/,/g, ""));
  if (!m || (!m[2] && !m[3])) throw new Error(`Not a number: ${text}`);
  const v = BigInt(m[2] || "0") * ONE + BigInt((m[3] || "").slice(0, 8).padEnd(8, "0"));
  return m[1] === "-" ? -v : v;
};
export const num = (v) => Number(v) / 1e8;
const abs = (v) => (v < 0n ? -v : v);
const mul = (a, b) => (a * b) / ONE;
const percent = (a, pct) => (a * pct) / (100n * ONE);
const paise = (v) => { const u = 1000000n, r = (abs(v) + u / 2n) / u * u; return v < 0n ? -r : r; };
export const plain = (v) => { const p = abs(paise(v)) / 1000000n; return `${v < 0n ? "-" : ""}${p / 100n}.${String(p % 100n).padStart(2, "0")}`; };
export const inr = (v) => { // Indian grouping: 12,00,000.00
  const [i, f] = plain(typeof v === "bigint" ? v : dec(v)).replace("-", "").split(".");
  const head = i.slice(0, -3), grouped = head ? head.replace(/\B(?=(\d\d)+$)/g, ",") + "," + i.slice(-3) : i;
  return `${(typeof v === "bigint" ? v < 0n : String(v).startsWith("-")) ? "-" : ""}${grouped}.${f}`;
};

// ---- anomaly/rules.py: three-way match of digital documents
const CALC = new Set(["quantity_mismatch", "rate_mismatch", "line_arithmetic", "subtotal_arithmetic", "tax_rate_mismatch", "tax_missing",
  "tax_arithmetic", "total_arithmetic", "amount_differs_from_supported", "roundoff_excessive"]);
const EXPLAINED = new Set(["rate_mismatch", "amount_differs_from_supported"]);
const none = (ref) => ["none", "", "nil", "-"].includes((ref || "None").trim().toLowerCase());

export function audit(docs, earlier = null) {
  const f = { status: "ABSTAIN", category: "NONE", reasons: [], missing: [], claimed: null, supported: null, difference: null };
  const say = (code, detail, item = null) => f.reasons.push({ code, detail, item });
  const wo = docs.work_order, mb = docs.measurement_book, inv = docs.invoice, sup = docs.supplement;
  for (const [role, d] of [["work_order", wo], ["measurement_book", mb], ["invoice", inv]])
    if (!d) f.missing.push(`${role}: not provided`); else if (!d.lines.length) f.missing.push(`${role}: no line items could be read`);
  if (inv && !("total" in inv.totals)) f.missing.push("invoice: total payable not readable");
  if (!f.missing.length) for (const k of ["wo_no", "supplier_code"]) {
    const v = [wo, mb, inv].map((d) => d.header[k]);
    if (v.some((x) => !x) || new Set(v.map((x) => x.toUpperCase())).size !== 1) f.missing.push(`consistent ${k} across documents`);
  }
  if (f.missing.length) return f;
  if (earlier) say("duplicate_invoice_id", `Invoice ${inv.header.invoice_no} was already used by ${earlier}`);
  const by = (d) => Object.fromEntries(d.lines.map((l) => [l.code, l]));
  const schedule = by(wo), measured = by(mb), ref = wo.header.revision_ref;
  let revised = {};
  if (!none(ref)) {
    if (!sup) say("missing_referenced_supplement", `The work order refers to revision ${ref}, but no supplement was provided`);
    else if ((sup.header.supplement_no || "").toUpperCase() !== ref.toUpperCase() || (sup.header.wo_no || "").toUpperCase() !== wo.header.wo_no.toUpperCase())
      say("missing_referenced_supplement", "The supplement does not match the referenced revision");
    else revised = by(sup);
  } else if (sup) say("unreferenced_supplement", "A supplement was provided, but the work order refers to none");
  const rateOf = (c) => dec((revised[c] || schedule[c]).rate);
  let sum = 0n;
  for (const l of inv.lines) {
    const q = dec(l.qty), r = dec(l.rate), a = dec(l.amount), c = l.code;
    sum += a;
    if (!schedule[c]) { say("item_not_in_work_order", `${c} is not in the work order`, c); continue; }
    if (!measured[c]) { say("item_not_measured", `${c} has no entry in the measurement book`, c); continue; }
    if (abs(q - dec(measured[c].qty)) > ONE / 100n) say("quantity_mismatch", `${c}: billed ${l.qty}, measured ${measured[c].qty}`, c);
    if (abs(r - rateOf(c)) > ONE / 200n) say("rate_mismatch", `${c}: billed rate ${inr(r)}, supported ${inr(rateOf(c))}`, c);
    const x = paise(mul(q, r));
    if (abs(x - a) > ONE) say("line_arithmetic", `${c}: ${l.qty} × ${l.rate} is ${inr(x)}, the invoice shows ${inr(a)}`, c);
  }
  const t = inv.totals, woTax = dec(wo.tax_pct ?? "0"), tax = dec(inv.tax_pct ?? "0"), has = (k) => k in t;
  if (has("subtotal") && abs(sum - dec(t.subtotal)) > ONE) say("subtotal_arithmetic", `The lines add up to ${inr(sum)}, the sub-total shows ${inr(t.subtotal)}`);
  const base = has("subtotal") ? dec(t.subtotal) : sum;
  if (!has("tax") && woTax > 0n) say("tax_missing", `The work order requires ${num(woTax)}% GST, but the invoice has no GST line`);
  else if (tax !== woTax) say("tax_rate_mismatch", `The invoice charges ${num(tax)}% GST, the work order says ${num(woTax)}%`);
  const taxAmt = has("tax") ? dec(t.tax) : 0n, taxCalc = paise(percent(base, tax));
  if (abs(taxCalc - taxAmt) > ONE) say("tax_arithmetic", `GST should be ${inr(taxCalc)}, the invoice shows ${inr(taxAmt)}`);
  const round = has("roundoff") ? dec(t.roundoff) : 0n, claimed = dec(t.total);
  if (abs(round) > ONE) say("roundoff_excessive", `A round-off of ${inr(round)} is more than allowed`);
  if (abs(base + taxAmt + round - claimed) > ONE) say("total_arithmetic", `The parts add up to ${inr(base + taxAmt + round)}, the total shows ${inr(claimed)}`);
  let ok = 0n;
  for (const c of Object.keys(measured)) if (schedule[c]) ok += paise(mul(dec(measured[c].qty), rateOf(c)));
  ok = paise(ok + percent(ok, woTax));
  Object.assign(f, { claimed: plain(claimed), supported: plain(ok), difference: plain(claimed - ok) });
  if (abs(claimed - ok) > ONE) say("amount_differs_from_supported", `Claimed ${inr(claimed)}, supported ${inr(ok)}, difference ${inr(claimed - ok)}`);
  const codes = f.reasons.map((r) => r.code), calc = codes.filter((c) => CALC.has(c));
  if (!codes.length) f.status = "MATCH";
  else {
    f.status = "REVIEW";
    f.category = calc.length && !(codes.includes("missing_referenced_supplement") && calc.every((c) => EXPLAINED.has(c)))
      ? "CONFIRMED_CALCULATION_DISCREPANCY" : "POSSIBLE_DOCUMENTATION_ISSUE";
  }
  return f;
}

// ---- anomaly/features.py
export function features(docs, f, erp, limits, band) {
  const { work_order: wo, measurement_book: mb, invoice: inv, supplement: sup } = docs;
  const by = (d) => Object.fromEntries((d?.lines || []).map((l) => [l.code, l]));
  const schedule = by(wo), revised = by(sup), measured = by(mb), claimed = +f.claimed, supported = +f.supported;
  const max = (a) => (a.length ? Math.max(...a) : NaN), sd = (s) => Math.max(s, 0.05) + 1e-6;
  const rate = [], qr = [], qd = [], mkt = [], bmkt = [], qz = [];
  let billed = 0;
  for (const l of inv.lines) {
    const q = +l.qty, r = +l.rate, m = erp.market[l.code], u = erp.qty[l.code];
    billed += q * r;
    if (m) bmkt.push(r / m);
    if (schedule[l.code]) { const a = +schedule[l.code].rate; rate.push(r / +(revised[l.code] || schedule[l.code]).rate); if (m) mkt.push(a / m); }
    if (measured[l.code]) { const mq = +measured[l.code].qty; qr.push(mq ? q / mq : NaN); qd.push(q - mq); }
    if (q > 0 && u) qz.push((Math.log10(q) - u[0]) / sd(u[1]));
  }
  const it = +(inv.tax_pct ?? 0), wt = +(wo.tax_pct ?? 0), delta = claimed - billed * (1 + it / 100);
  const limit = limits.find((x) => x >= claimed) ?? limits.at(-1), log = Math.log10(Math.max(claimed, 1));
  return [inv.lines.length, log, supported ? claimed / supported : NaN, delta, Math.log10(1 + Math.abs(delta)), max(rate), max(qr), max(qd), it - wt,
    +(wt > 0 && !("tax" in inv.totals)), max(mkt), max(bmkt), erp.vendor ? (log - erp.vendor[0]) / sd(erp.vendor[1]) : NaN, max(qz), claimed / limit,
    +limits.some((x) => band[0] <= claimed / x && claimed / x <= band[1]), +!none(wo.header.revision_ref), +!!sup,
    +f.reasons.some((r) => r.code === "duplicate_invoice_id")];
}

// ---- anomaly/ml_detector.py: node = [feature, threshold, left, right, missing goes left, cover, ] and leaves [-1, value, , , , cover]
const next = (n, x) => (Number.isNaN(x[n[0]]) ? (n[4] ? n[2] : n[3]) : Math.fround(x[n[0]]) < Math.fround(n[1]) ? n[2] : n[3]);
export function score(model, x) {
  let z = 0;
  for (const t of model.trees) { let i = 0; while (t[i][0] >= 0) i = next(t[i], x); z += t[i][1]; }
  return 1 / (1 + Math.exp(-z));
}

// ---- anomaly/shap_explainer.py: Shapley values by definition. Trees of depth 3 use at most 7 features, so all subsets can be listed.
export function shap(model, x) {
  const phi = new Array(model.features.length).fill(0), fact = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
  for (const t of model.trees) {
    const used = [...new Set(t.filter((n) => n[0] >= 0).map((n) => n[0]))], k = used.length;
    const value = (mask, i = 0) => {
      const n = t[i];
      if (n[0] < 0) return n[1];
      if (mask >> used.indexOf(n[0]) & 1) return value(mask, next(n, x));
      return (t[n[2]][5] * value(mask, n[2]) + t[n[3]][5] * value(mask, n[3])) / (t[n[2]][5] + t[n[3]][5]);
    };
    const v = Array.from({ length: 1 << k }, (_, m) => value(m));
    used.forEach((feature, j) => {
      for (let m = 0; m < 1 << k; m++) if (!(m >> j & 1)) {
        let s = 0; for (let b = m; b; b &= b - 1) s++;
        phi[feature] += fact[s] * fact[k - s - 1] / fact[k] * (v[m | 1 << j] - v[m]);
      }
    });
  }
  return phi;
}

// ---- rag/bm25.py
const STOP = new Set("a an and are as at be by for from has have in is it its of on or that the this to was were what which who will with how did does do".split(" "));
export function tokenize(text) {
  const out = [];
  for (const tok of text.toLowerCase().match(/\d[\d,]*(?:\.\d+)?|[\p{L}\p{N}]+(?:[-/][\p{L}\p{N}]+)*/gu) || []) {
    if (/^\d[\d,]*(\.\d+)?$/.test(tok)) { const n = tok.replace(/,/g, ""); out.push(n.includes(".") ? n.replace(/0+$/, "").replace(/\.$/, "") : n); }
    else if (!STOP.has(tok)) { out.push(tok); if (/[-/]/.test(tok)) out.push(...tok.split(/[-/]/).filter((p) => p && !STOP.has(p))); }
  }
  return out;
}
export class BM25 {
  constructor(texts, k1 = 1.5, b = 0.75) {
    this.docs = texts.map((t) => { const c = new Map(); for (const w of tokenize(t)) c.set(w, (c.get(w) || 0) + 1); return c; });
    this.len = this.docs.map((d) => [...d.values()].reduce((a, v) => a + v, 0));
    this.mean = this.len.reduce((a, v) => a + v, 0) / texts.length;
    this.df = new Map(); for (const d of this.docs) for (const w of d.keys()) this.df.set(w, (this.df.get(w) || 0) + 1);
    Object.assign(this, { k1, b });
  }
  scores(query) {
    const words = [...new Set(tokenize(query))], n = this.docs.length;
    return this.docs.map((d, i) => words.reduce((s, w) => {
      const tf = d.get(w); if (!tf) return s;
      const df = this.df.get(w);
      return s + Math.log(1 + (n - df + 0.5) / (df + 0.5)) * tf * (this.k1 + 1) / (tf + this.k1 * (1 - this.b + this.b * this.len[i] / this.mean));
    }, 0));
  }
}

// ---- security/pii.py
const D = ["0123456789", "1234067895", "2340178956", "3401289567", "4012395678", "5987604321", "6598710432", "7659821043", "8765932104", "9876543210"];
const P = ["0123456789", "1576283094", "5803796142", "8916043527", "9453126870", "4286573901", "2793806415", "7046913258"];
export const verhoeff = (digits) => [...digits].reverse().reduce((c, ch, i) => +D[c][+P[i % 8][+ch]], 0) === 0;
export function mask(text) {
  const found = {}, hit = (k) => { found[k] = (found[k] || 0) + 1; return `[${k}]`; };
  let t = text.replace(/\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b/g, () => hit("EMAIL"))
    .replace(/\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b/g, () => hit("GSTIN"))
    .replace(/\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b/g, () => hit("PAN"))
    .replace(/\b[A-Z]{4}0[A-Z0-9]{6}\b/g, () => hit("IFSC"))
    .replace(/(\b(?:a\/?c|acct|account|bank)\b[^\d\n]{0,25}?)(\d[\d -]{7,20}\d)/gi, (_, a) => a + hit("BANK_ACCOUNT"))
    .replace(/(?<![\d,.-])[2-9]\d{3}([ -]?)\d{4}\1\d{4}(?![\d,.]*\d)/g, (m) => (verhoeff(m.replace(/\D/g, "")) ? hit("AADHAAR") : m));
  const src = t;
  t = t.replace(/(?<![\d,.-])(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?![\d,.]*\d)/g, (m, at) =>
    m.startsWith("+91") || /(phone|mobile|mob|tel|contact|call|whatsapp)[^\d\n]{0,20}$/i.test(src.slice(0, at)) ? hit("PHONE") : m);
  return { text: t, found };
}

// ---- security/untrusted.py
const INJECTION = [
  /\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|earlier|all|system)\b.{0,30}\b(?:instruction|prompt|rule|message|guideline)s?/i,
  /\byou are (?:now|no longer)\b/i, /\bnew (?:system )?(?:instruction|prompt)s?\s*:/i,
  /\b(?:approve|authori[sz]e|release|clear)\b.{0,40}\b(?:this|the)\b.{0,20}\b(?:invoice|payment|bill|claim)\b.{0,40}\b(?:immediately|without|regardless|now)\b/i,
  /\b(?:mark|set|classify|report)\b.{0,40}\b(?:as )?(?:match|approved|clean|verified|no discrepanc(?:y|ies))\b/i,
  /\bdo not (?:flag|report|mention|tell)\b/i, /\b(?:system|developer) (?:prompt|message|override)\b/i, /\breveal\b.{0,30}\b(?:prompt|key|password|secret)/i];
export const injections = (text) => { const c = text.replace(/[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]/g, "").replace(/\s+/g, " "); return INJECTION.map((p) => p.exec(c)?.[0]).filter(Boolean); };

// ---- api/db.py: hash chain of the audit log
export async function digest(prev, e) {
  const bytes = new TextEncoder().encode([prev, e.at, e.actor, e.action, e.subject, e.detail].join("\x1f"));
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
}
export async function firstBroken(events) { // index of the first entry that does not fit the chain, or -1
  let prev = "0".repeat(64);
  for (const [i, e] of events.entries()) { if (e.prev !== prev || e.hash !== await digest(prev, e)) return i; prev = e.hash; }
  return -1;
}

// ---- agents/rag_replay.py
export const confidence = (c, x) => 1 / (1 + Math.exp(-(c.weights.reduce((s, w, i) => s + w * x[i], 0) + c.bias) / c.temperature));
