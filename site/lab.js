// "Cheat the auditor": rebuilds the documents of one clean case from the visitor's changes.
import { audit, dec, features, inr, plain, score, shap } from "./engine.js";

const cents = (x) => (Math.round(x * 100) / 100).toFixed(2);
export const start = (c) => ({ lines: c.docs.invoice.lines.map((l) => {
  const find = (role) => c.docs[role]?.lines.find((x) => x.code === l.code);
  return { code: l.code, name: l.description, unit: l.unit, agreed: (find("supplement") || find("work_order")).rate, measured: find("measurement_book").qty, qty: l.qty, rate: l.rate };
}), gst: true, extra: 0, reused: false, supplement: true });

// Each trick changes a copy of the clean state. `papers` = the other documents are forged as well, so nothing contradicts anything.
export const TRICKS = [
  { id: "qty", name: "Bill 10% more than was measured", do: (s) => { s.lines[0].qty = cents(s.lines[0].measured * 1.1); } },
  { id: "rate", name: "Raise one rate by 5%", do: (s) => { s.lines[0].rate = cents(s.lines[0].agreed * 1.05); } },
  { id: "total", name: "Add ₹5,000 to the total", do: (s) => { s.extra = 5000; } },
  { id: "gst", name: "Leave out the GST line", do: (s) => { s.gst = false; } },
  { id: "again", name: "Reuse an old invoice number", do: (s) => { s.reused = true; } },
  { id: "paper", name: "Hide the rate agreement", do: (s) => { s.supplement = false; } },
  { id: "bigqty", papers: true, name: "Forge the measurement book too: 5 × the quantity", do: (s) => { for (const l of s.lines) l.qty = l.measured = cents(l.measured * 5); } },
  { id: "bigrate", papers: true, name: "Forge the work order too: 1.6 × the rate", do: (s) => { for (const l of s.lines) l.rate = l.agreed = cents(l.agreed * 1.6); } },
  { id: "limit", papers: true, name: "Forge it all, just under an approval limit", do: (s, m) => {
    const now = s.lines.reduce((a, l) => a + l.qty * l.rate, 0) * 1.18, limit = m.limits.find((x) => x > now) ?? m.limits.at(-1);
    for (const l of s.lines) l.qty = l.measured = cents(l.measured * limit * 0.975 / now);
  } }];

export function documents(c, s) {
  const d = structuredClone(c.docs), pct = c.docs.work_order.tax_pct, round = (v) => plain(v);
  const line = (role, code) => d[role]?.lines.find((x) => x.code === code);
  let sum = 0n;
  s.lines.forEach((l, i) => {
    line("measurement_book", l.code).qty = l.measured;
    const original = c.docs.supplement?.lines.find((x) => x.code === l.code) ? "supplement" : "work_order";
    line(original, l.code).rate = l.agreed;
    if (original === "supplement" && l.agreed !== c.docs.supplement.lines.find((x) => x.code === l.code).rate)
      line("work_order", l.code).rate = cents(c.docs.work_order.lines.find((x) => x.code === l.code).rate * l.agreed / c.docs.supplement.lines.find((x) => x.code === l.code).rate);
    const amount = round(dec(l.qty) * dec(l.rate) / 100000000n);
    Object.assign(d.invoice.lines[i], { qty: l.qty, rate: l.rate, amount });
    sum += dec(amount);
  });
  const tax = s.gst ? dec(round(sum * dec(pct) / 10000000000n)) : 0n;
  d.invoice.totals = { subtotal: round(sum), ...(s.gst ? { tax: round(tax) } : {}), total: round(sum + tax + dec(String(s.extra))) };
  d.invoice.tax_pct = s.gst ? pct : null;
  if (!s.supplement) delete d.supplement;
  return d;
}

export function judge(c, s, model) {
  const docs = documents(c, s), finding = audit(docs, s.reused ? "PC-0001" : null);
  if (finding.status === "ABSTAIN") return { docs, finding };
  const x = features(docs, finding, c.erp, model.limits, model.band), phi = shap(model, x), p = score(model, x);
  const top = phi.map((v, i) => ({ feature: model.features[i], shap: v, value: x[i] })).sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap)).slice(0, 4);
  return { docs, finding, p, flag: p >= model.threshold, top };
}
export { inr };
