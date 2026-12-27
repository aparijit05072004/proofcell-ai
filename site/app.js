import * as E from "./engine.js";
import * as Lab from "./lab.js";

const $ = (id) => document.getElementById(id);
const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const load = (n) => fetch(`data/${n}.json`).then((r) => { if (!r.ok) throw new Error(`${n}: ${r.status}`); return r.json(); });
const words = (code) => code.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
const icon = (kind) => `<svg viewBox="0 0 36 36" aria-hidden="true"><circle cx="18" cy="18" r="16" fill="none" stroke="currentColor" stroke-width="3"/><path d="${{ bad: "m12 12 12 12m0-12L12 24", good: "m10 19 6 6 11-13", warn: "M18 9v12m0 4v3", mute: "M10 18h16" }[kind]}" fill="none" stroke="currentColor" stroke-width="3.6"/></svg>`;
const VERDICT = { CONFIRMED_CALCULATION_DISCREPANCY: ["bad", "Calculation discrepancy"], POSSIBLE_DOCUMENTATION_ISSUE: ["warn", "Documentation issue"], SUSPECTED_ANOMALY: ["warn", "Unusual, worth a look"], NO_DISCREPANCY: ["good", "Everything fits"], INSUFFICIENT_EVIDENCE: ["mute", "Withheld: evidence too weak"] };
const stamp = (kind, text) => `<p class="stamp ${kind}">${icon(kind)}${esc(text)}</p>`;
const ROLE = { invoice: "Invoice", work_order: "Work order", measurement_book: "Measurement book", supplement: "Rate agreement" };
const FEATURE = { n_lines: "Number of lines", log_claimed: "Size of the claim", amount_ratio: "Claimed against supported", calc_delta: "Arithmetic gap", abs_calc_delta_log: "Arithmetic gap (log)", rate_ratio_max: "Billed against agreed rate", qty_ratio_max: "Billed against measured quantity", qty_diff_max: "Extra quantity", tax_pct_delta: "GST difference", gst_line_missing: "GST line missing", market_rate_ratio_max: "Agreed rate against market", billed_market_ratio_max: "Billed rate against market", vendor_zscore: "Unusual for this supplier", qty_zscore_max: "Unusual quantity", limit_ratio: "Share of approval limit", is_near_threshold: "Just under a limit", has_revision: "Rate revision named", supplement_present: "Rate agreement attached", duplicate_id_seen: "Invoice number seen before" };
const tabs = (el, items, current, pick) => {
  el.innerHTML = items.map(([k, label]) => `<button data-k="${esc(k)}" aria-pressed="${k === current}">${esc(label)}</button>`).join("");
  el.onclick = (e) => { const b = e.target.closest("button"); if (!b) return; for (const x of el.children) x.setAttribute("aria-pressed", x === b); pick(b.dataset.k); };
};
const push = (list) => { const m = Math.max(...list.map((c) => Math.abs(c.shap)), 0.01); return `<div class="push">${list.map((c) => `<div>${esc(FEATURE[c.feature] || c.feature)}</div><span title="${c.shap.toFixed(2)}"><i class="${c.shap > 0 ? "up" : "down"}" style="width:${Math.abs(c.shap) / m * 48}%"></i></span>`).join("")}</div>`; };
const meter = (p, t) => `<div class="meter ${p >= t ? "hot" : ""}" role="img" aria-label="Score ${p.toFixed(2)}, alert from ${t.toFixed(2)}"><i style="width:${p * 100}%"></i><b data-t="alert from ${t.toFixed(2)}" style="left:${t * 100}%"></b></div>`;

// ------------------------------------------------------------------------------------------ case desk
const DESK = [["Money does not add up", [["PC-0001", "More billed than measured"], ["PC-0045", "One of four lines raised"], ["PC-0047", "Rate above the work order"], ["PC-0053", "Total is wrong"], ["PC-0064", "GST line missing"]]],
  ["Papers do not add up", [["PC-0004", "Invoice number used twice"], ["PC-0115", "Rate agreement not attached"]]],
  ["Looks right, still unusual", [["PC-0017", "Just under an approval limit"], ["PC-0050", "Far more than usual"], ["PC-0036", "Far above market price"], ["PC-0011", "False alarm by the model"]]],
  ["Nothing wrong", [["PC-0006", "Everything fits"], ["PC-0002", "Higher rate, properly agreed"], ["PC-0023", "Three lines, revised rates"]]],
  ["Bad scans", [["PC-0194", "Misread comma, no accusation", 1], ["PC-0024", "Unreadable quantity", 1], ["PC-0129", "Supplier code cut off", 1], ["PC-0167", "One digit in doubt", 1]]]];
let cases, model, passages, now = { id: "PC-0001", doc: "invoice", scan: false, at: 0, extra: null };
const current = () => cases.find((c) => c.id === now.id);
const result = () => (now.scan ? current().scan : current().digital);
const marks = () => [...result().reasons, ...result().unverified].flatMap((r, i) => r.evidence.map((e) => ({ ...e, i })));

function openCase(id, scan = false, doc = "invoice", extra = null) { now = { id, scan, doc, at: 0, extra }; drawDesk(); }
function drawCases() {
  $("cases").innerHTML = DESK.map(([g, list]) => `<h4>${g}</h4>${list.map(([id, name, scan]) => `<button role="option" tabindex="-1" data-id="${id}" data-scan="${scan || ""}" aria-selected="${id === now.id}">${name}<small>${id}${scan ? ", scan" : ""}</small></button>`).join("")}`).join("");
}
$("cases").onclick = (e) => { const b = e.target.closest("button"); if (b) openCase(b.dataset.id, !!b.dataset.scan); };
$("cases").onkeydown = (e) => {
  if (!["ArrowDown", "ArrowUp", "ArrowLeft", "ArrowRight"].includes(e.key)) return;
  e.preventDefault();
  const all = [...$("cases").querySelectorAll("button")], i = all.findIndex((b) => b.dataset.id === now.id) + (/Down|Right/.test(e.key) ? 1 : -1), b = all[Math.max(0, Math.min(all.length - 1, i))];
  openCase(b.dataset.id, !!b.dataset.scan); $("cases").querySelector("[aria-selected=true]").scrollIntoView({ block: "nearest", inline: "nearest" });
};
$("usescan").onchange = (e) => { now.scan = e.target.checked; now.at = 0; now.doc = "invoice"; drawDesk(); };

function drawDesk() {
  const c = current(), docs = Object.keys(ROLE).filter((r) => c.docs[r]);
  drawCases();
  $("scanbox").hidden = !c.scan; $("scanbox").style.display = c.scan ? "" : "none"; $("usescan").checked = now.scan;
  tabs($("tabs"), docs.map((d) => [d, ROLE[d]]), now.doc, (k) => { now.doc = k; now.extra = null; drawPage(); });
  drawPage(); drawVerdict();
}
function drawPage() {
  const c = current(), here = marks().filter((e) => e.doc === now.doc), on = (e) => e.i === now.at && !now.extra;
  if (now.doc === "measurement_book") {
    const cells = Object.fromEntries(here.filter((e) => e.cell).map((e) => [e.cell.split("!")[1], e]));
    $("page").innerHTML = `<div class="scroll"><table class="grid"><tr><th></th>${c.sheet[0].map((_, i) => `<th>${"ABCDEFGH"[i]}</th>`).join("")}</tr>${c.sheet.map((r, y) => `<tr><th>${y + 1}</th>${r.map((v, x) => { const e = cells["ABCDEFGH"[x] + (y + 1)]; return `<td class="${e ? "mark" : ""} ${e && on(e) ? "on" : ""}">${esc(v)}</td>`; }).join("")}</tr>`).join("")}</table></div>`;
  } else {
    const key = now.doc === "invoice" && now.scan ? "scan" : now.doc, [w, h] = c.pages[key], boxes = now.extra ? now.extra.map((b) => ({ bbox: b, i: -1 })) : here;
    const low = Math.max(0.42, ...boxes.filter((e) => e.bbox).map((e) => e.bbox[3] + 0.05), 0.2 + (c.docs[now.doc].lines.length + 8) * 0.023);
    $("page").innerHTML = `<div class="paper" style="aspect-ratio:${w}/${h * Math.min(1, low)}"><div><img src="img/${c.id}-${key}.webp" width="${w}" height="${h}" alt="${ROLE[now.doc]} of ${c.id}">${boxes.filter((e) => e.bbox).map((e) => `<button class="box ${on(e) ? "on" : ""}" data-i="${e.i}" aria-label="Evidence: ${esc(e.text || "passage")}" style="left:${e.bbox[0] * 100}%;top:${e.bbox[1] * 100}%;width:${(e.bbox[2] - e.bbox[0]) * 100}%;height:${(e.bbox[3] - e.bbox[1]) * 100}%"></button>`).join("")}</div></div>`;
  }
  const e = marks().find((m) => on(m) && m.doc === now.doc);
  $("where").textContent = now.extra ? (now.extra.length ? "The marked passage is the search result." : `The search result comes from this ${now.doc === "measurement_book" ? "sheet" : "document"}.`) : e ? `Cited: “${e.text}” on the ${ROLE[now.doc].toLowerCase()}, ${e.cell ? `cell ${e.cell}` : "page 1"}${e.second_reading !== undefined ? `. Second reader: “${e.second_reading}”` : ""}` : here.length ? "Yellow marks the cited figures. Select one to see the finding." : "No finding cites this document.";
}
$("page").onclick = (e) => { const b = e.target.closest(".box"); if (b && b.dataset.i >= 0) { now.at = +b.dataset.i; drawPage(); drawVerdict(); } };

function drawVerdict() {
  const c = current(), r = result(), [kind, text] = VERDICT[r.classification], a = r.anomaly, all = [...r.reasons, ...r.unverified];
  const finds = all.map((f, i) => `<li><button data-i="${i}" aria-pressed="${i === now.at}">${esc(words(f.code))}<small>${esc(f.detail.replace(/\b\d{4,}\.\d\d\b/g, (m) => E.inr(m)))}${f.why_unverified ? `. Not reported: ${esc(f.why_unverified)}` : ""}</small></button></li>`).join("");
  const needs = r.missing.map((m) => `<li>${esc(m.replace(/ at \[[^\]]*\]/, ""))}</li>`).join("");
  $("verdict").innerHTML = `${stamp(kind, text)}
    ${r.claimed ? `<dl class="money"><div><dt>Claimed</dt><dd>₹ ${E.inr(r.claimed)}</dd></div><div><dt>Supported by the documents</dt><dd>₹ ${E.inr(r.supported)}</dd></div><div class="last"><dt>Difference</dt><dd>₹ ${E.inr(r.difference)}</dd></div></dl>` : ""}
    ${finds ? `<ul class="find">${finds}</ul>` : r.classification === "NO_DISCREPANCY" ? "<p>Quantities, rates, tax and total agree with the work order and the measurement book.</p>" : needs ? "" : "<p>All papers agree with each other. Only the model finds this invoice unusual, so it asks for a second look. That is a hint, not proof.</p>"}
    ${needs ? `<div><b>What a person should check</b><ul>${needs}</ul></div>` : ""}
    ${a.xgb_probability !== undefined ? `<div><b>Anomaly model: ${a.xgb_probability.toFixed(2)}</b>${meter(a.xgb_probability, a.threshold)}<details ${r.classification === "SUSPECTED_ANOMALY" ? "open" : ""}><summary>What moved the score</summary>${push(a.shap)}<p class="note">Red raises the score, blue lowers it (SHAP values).</p></details></div>` : ""}
    ${r.calculations.length ? `<details><summary>Every calculation, step by step</summary><table>${r.calculations.map((k) => `<tr><td>${esc(k.label)}<br><span class="note">${k.operands.map((o) => esc(E.inr(o))).join({ multiply: " × ", add: " + ", percent: " at % " }[k.operation] || ", ")}</span></td><td>${E.inr(k.result)}</td></tr>`).join("")}</table></details>` : ""}
    <div class="decide"><b>You are the reviewer. Your decision?</b><div><button data-d="APPROVED">Agree</button><button data-d="REJECTED">Disagree</button><button data-d="NEEDS_MORE_EVIDENCE">Ask for evidence</button></div><span id="decided"></span></div>`;
}
$("verdict").onclick = async (e) => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.i) { now.at = +b.dataset.i; now.extra = null; const list = marks().filter((m) => m.i === now.at); if (list.length && !list.some((m) => m.doc === now.doc)) now.doc = list[0].doc; drawDesk(); }
  if (b.dataset.d) { await record("reviewer", b.dataset.d, now.id, `${VERDICT[result().classification][1]}, difference INR ${result().difference ?? "unknown"}`); $("decided").innerHTML = `Recorded: ${esc(words(b.dataset.d.toLowerCase()))}. <a href="#guards">See it in the log</a>`; }
};

// ------------------------------------------------------------------------------------------ cheat lab
let base, state, trick = null;
function drawTricks() {
  $("tricks").innerHTML = Lab.TRICKS.map((t) => `<button data-t="${t.id}" aria-pressed="${t.id === trick}">${esc(t.name)}</button>`).join("") + '<button class="reset" data-t="">Start again</button>';
}
$("tricks").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; state = Lab.start(base); trick = b.dataset.t || null; if (trick) Lab.TRICKS.find((t) => t.id === trick).do(state, model); drawTricks(); drawSheet(); drawJudges(); };
function drawSheet() {
  $("sheet").innerHTML = `<thead><tr><th>Work item</th><th>Agreed rate</th><th>Measured</th><th class="own">You bill: quantity</th><th class="own">You bill: rate</th></tr></thead><tbody>${state.lines.map((l, i) => `<tr><td>${esc(l.name)}</td><td data-label="Agreed rate">${E.inr(l.agreed)}</td><td data-label="Measured">${E.inr(l.measured)} ${esc(l.unit)}</td><td class="own" data-label="You bill: quantity"><input id="qty${i}" data-i="${i}" data-k="qty" inputmode="decimal" value="${esc(l.qty)}" aria-label="Billed quantity of ${esc(l.name)}"></td><td class="own" data-label="You bill: rate"><input id="rate${i}" data-i="${i}" data-k="rate" inputmode="decimal" value="${esc(l.rate)}" aria-label="Billed rate of ${esc(l.name)}"></td></tr>`).join("")}</tbody>`;
}
$("sheet").oninput = (e) => { const { i, k } = e.target.dataset; try { if (E.dec(e.target.value) <= 0n) throw 0; state.lines[i][k] = e.target.value.replace(/,/g, "").trim(); e.target.setCustomValidity(""); e.target.classList.remove("off"); trick = null; drawTricks(); drawJudges(); } catch { e.target.classList.add("off"); } };
$("sum").onchange = (e) => { state[e.target.id] = e.target.checked; trick = null; drawTricks(); drawJudges(); };
function drawJudges() {
  const j = Lab.judge(base, state, model), f = j.finding, rules = f.status !== "MATCH";
  const box = (id, label) => `<label><input type="checkbox" id="${id}" ${state[id] ? "checked" : ""}>${label}</label>`;
  const active = document.activeElement?.id;
  $("sum").innerHTML = `${box("gst", "GST line")}${box("supplement", "Rate agreement attached")}${box("reused", "Old invoice number")}<span>Total payable</span><strong>₹ ${E.inr(j.docs.invoice.totals.total)}</strong>`;
  if (["gst", "supplement", "reused"].includes(active)) $(active).focus();
  $("judges").innerHTML = `<div class="judge"><h3>Rules</h3>${rules ? stamp("bad", "Caught") : stamp("good", "All documents agree")}${rules ? `<ul>${f.reasons.map((r) => `<li>${esc(r.detail)}</li>`).join("")}</ul>` : "<p>No contradiction between the three documents.</p>"}</div>
    <div class="judge"><h3>Trained model</h3>${j.flag ? stamp("warn", "Unusual") : stamp("good", "Looks normal")}<div><span class="score">Score ${j.p.toFixed(2)}</span>${meter(j.p, model.threshold)}</div>${push(j.top)}</div>
    <p><b>${!rules && !j.flag ? (trick === "limit" ? "You got through. Forged papers just under a limit look like honest ones here. That is why nothing is ever paid without a person." : "Nothing to catch. This invoice is clean.") : rules ? (j.flag ? "Caught twice. The rules alone are proof enough." : "Caught by the rules. The model alone would have missed it.") : "The rules were fooled, the model was not. It asks a person to take a second look."}</b></p>`;
}

// ------------------------------------------------------------------------------------------ scans
const scan = { id: "PC-0194", kind: "ssl" };
const drawScan = () => { $("before").src = `img/lab-${scan.id}-raw.webp`; $("after").src = `img/lab-${scan.id}-${scan.kind}.webp`; };
$("split").oninput = (e) => $("compare").style.setProperty("--at", `${e.target.value}%`);
function drawScans(R) {
  tabs($("labcase"), [["PC-0194", "Dark corner"], ["PC-0167", "Blurred"], ["PC-0001", "Tilted"]], scan.id, (k) => { scan.id = k; drawScan(); });
  tabs($("labkind"), [["ssl", "Learned denoiser"], ["threshold", "Classic threshold"]], scan.kind, (k) => { scan.kind = k; drawScan(); });
  drawScan();
  const bad = cases.find((c) => c.id === "PC-0194").scan.unverified[0], e = bad.evidence[0];
  $("readers").innerHTML = `<h3>What saved PC-0194</h3><p>One comma was misread in the total. Taken at face value, the invoice would claim a tenth of its real amount and look wrong.</p><dl class="reading"><dt>First reader</dt><dd><mark>${esc(e.text)}</mark></dd><dt>Second reader</dt><dd><mark>${esc(e.second_reading)}</mark></dd></dl><p>The two disagree, so nothing is reported as a finding. The system names the value and asks a person to look at it.</p><p><a href="#desk" id="open194">Open this scan on the case desk</a></p>`;
  $("open194").onclick = () => openCase("PC-0194", true);
  const s = R.scans, parts = [[s.n_none, "Same decision as on the clean original", "#0f3d9e"], [s.n_same_status, "Same status, other details", "#2c62d6"], [s.n_safe_abstain, "Withheld and passed to a person", "#5d6780"]];
  $("scanbar").innerHTML = `<h3>${s.cases} damaged scans: ${s.n_false_alarm} false alarms, ${s.n_missed_discrepancy} missed problems</h3>${seg(parts)}`;
}
const seg = (parts) => { const n = parts.reduce((a, p) => a + p[0], 0); return `<div class="seg" role="img" aria-label="${parts.map((p) => `${p[1]}: ${p[0]}`).join(", ")}">${parts.filter((p) => p[0]).map((p) => `<i style="width:${p[0] / n * 100}%;background:${p[2]}" data-tip="${esc(p[1])}: ${p[0]} of ${n}">${p[0] / n > 0.05 ? p[0] : ""}</i>`).join("")}</div><ul class="key">${parts.map((p) => `<li><i style="background:${p[2]}"></i>${esc(p[1])}</li>`).join("")}</ul>`; };

// ------------------------------------------------------------------------------------------ wall
const SCENE = [["quantity_mismatch", "Billed more than measured"], ["rate_inflation", "Rate above the agreement"], ["total_error", "Wrong total"], ["missing_tax", "GST left out"], ["duplicate_id", "Invoice number reused"], ["missing_supplement", "Rate agreement missing"], ["rate_spike", "Agreed rate far above market"], ["quantity_spike", "Quantity far above usual"], ["near_threshold", "Just under an approval limit"], ["clean", "Honest invoice"], ["revised_rate", "Honest, with revised rate"]];
const view = { mode: "both", split: "test" };
let wallRows, R;
function drawWall() {
  const kind = ([, , , y, rule, p]) => { const ml = view.mode === "both" && p >= model.threshold; return y ? (rule ? 1 : ml ? 2 : 3) : rule || ml ? 4 : 0; };
  const rows = wallRows.filter((r) => view.split === "all" || r[1] === "test"), k = rows.map(kind), n = (x) => k.filter((v) => v === x).length;
  $("counts").innerHTML = [[1, "caught by the rules"], ...(view.mode === "both" ? [[2, "caught only by the model"]] : []), [3, "missed"], [4, "false alarms"], [0, "honest, left alone"]].map(([x, t]) => `<div><i class="swatch c${x}"></i><b>${n(x)}</b><span>${t}</span></div>`).join("");
  $("blocks").innerHTML = SCENE.map(([s, name]) => { const g = rows.map((r, i) => [r, k[i]]).filter(([r]) => r[2] === s); return g.length ? `<div><h4>${name}<span>${g.length}</span></h4><div class="cells">${g.sort((a, b) => a[1] - b[1]).map(([r, c]) => `<i class="cell c${c}" data-c="${r[0]}"></i>`).join("")}</div></div>` : ""; }).join("");
  const m = R.exp3.methods;
  $("wallnote").textContent = view.split === "test" ? `These 75 invoices come from suppliers that the model never saw in training. F1 score: rules ${m.rules.f1.toFixed(3)}, rules and model ${m["rules+xgboost"].f1.toFixed(3)}. Half of the invoices are fraudulent by design; in real life it would be far fewer.` : "All 500 invoices include the 350 that the model was trained on, so this view looks better than reality. The 75 test cases are the fair ones.";
}
const tip = $("tip");
document.addEventListener("pointermove", (e) => {
  const t = e.target.closest?.("[data-c],[data-tip]");
  if (!t) { tip.hidden = true; return; }
  if (t.dataset.c) { const r = wallRows.find((w) => w[0] === t.dataset.c); tip.textContent = `${r[0]}: ₹ ${E.inr(String(r[6]), 0)}. Rules: ${r[4] ? "finding" : "nothing found"}. Model score: ${r[5].toFixed(2)}${cases.some((c) => c.id === r[0]) ? ". Click to open" : ""}`; } else tip.textContent = t.dataset.tip;
  tip.hidden = false; tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`; tip.style.top = `${Math.min(e.clientY + 16, innerHeight - tip.offsetHeight - 8)}px`;
});
$("blocks").onclick = (e) => { const id = e.target.dataset.c; if (cases.some((c) => c.id === id)) { openCase(id); location.hash = "desk"; } };

// ------------------------------------------------------------------------------------------ ask
let bm25;
const HINTS = ["12,00,000.00", "revised rate supplementary agreement", "RCC concrete rate", "SUP-039"];
function search(q) {
  const found = bm25.scores(q).map((s, i) => [s, passages[i]]).filter(([s]) => s > 0).sort((a, b) => b[0] - a[0]).slice(0, 6), terms = new Set(E.tokenize(q));
  const light = (t) => esc(t).replace(/&#\d+;|[\p{L}\p{N}][\p{L}\p{N},./-]*/gu, (w) => (!w.startsWith("&") && E.tokenize(w).some((x) => terms.has(x)) ? `<mark>${w}</mark>` : w));
  $("hits").innerHTML = found.map(([s, p], i) => `<li><button data-i="${passages.indexOf(p)}"><small>${i + 1}. ${p.case}, ${(ROLE[p.doc] || p.doc).toLowerCase()} (score ${s.toFixed(1)})</small><p>${light(p.text.split("\n").slice(0, 7).join("\n"))}</p></button></li>`).join("") || "<li>No passage contains these words. Try an item, a supplier code or an amount.</li>";
}
$("search").onsubmit = (e) => { e.preventDefault(); search($("q").value); };
$("q").oninput = (e) => search(e.target.value);
$("hints").onclick = (e) => { if (e.target.tagName === "BUTTON") { $("q").value = e.target.textContent; search(e.target.textContent); } };
$("hits").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; const p = passages[b.dataset.i]; openCase(p.case, false, p.doc in ROLE ? p.doc : "invoice", p.boxes); location.hash = "desk"; };

const FILTER = { fixed: ["Exact calculation helped", (a) => a.math[2] && !a.single[2] && a.single[1]], wrong: ["Wrong answer stopped", (a) => a.math[1] && !a.math[2] && !a.replay[1]], lost: ["Right answer withheld", (a) => a.math[2] && !a.replay[1]], trap: ["No answer exists", (a) => !a.answerable], site: ["Construction", (a) => a.kind === "synthetic"], all: ["All 210", () => true] };
const CAUSE = { MISSING_EVIDENCE: "evidence missing", UNSUPPORTED_CLAIM: "wording not supported", ARITHMETIC_ERROR: "figure without source", OUTDATED_VERSION: "a later rate may apply", WRONG_OPERATION: "wrong operation", NEEDLESS_CALCULATION: "needless calculation", POOR_CHUNKING: "passage too narrow", OCR_NOISE: "scan noise" };
let answers, asked = [], at = 0;
function drawAnswer() {
  const a = asked[at], arm = (name, [text, said, ok], extra = "") => { const [k, w] = !said ? (a.answerable ? ["mute", "Refused"] : ["good", "Rightly refused"]) : ok ? ["good", "Correct"] : ["bad", "Wrong"]; return `<div class="arm ${k}"><h4>${name}</h4><strong>${w}</strong><p>${esc(text) || "No answer released."}</p>${extra}</div>`; };
  $("pos").textContent = `${at + 1} of ${asked.length}`;
  $("qa").innerHTML = `<div class="qa"><p class="question">${esc(a.question)}</p><p class="gold">${a.answerable ? `Correct answer: <mark>${esc(a.gold)}</mark>` : "The document does not contain the answer. The right reaction is to refuse."}</p><div class="arms">${arm("Language model alone", a.single)}${arm("With exact calculation", a.math)}${arm("With RAG Replay", a.replay, `<p class="note">Confidence ${a.confidence.toFixed(2)}, needed ${R.calibration.low.toFixed(2)}.${a.causes.length ? ` Tried again because: ${[...new Set(a.causes)].map((c) => CAUSE[c]).join(", ")}.` : ""}</p>`)}</div></div>`;
}
$("prev").onclick = () => { at = (at + asked.length - 1) % asked.length; drawAnswer(); };
$("next").onclick = () => { at = (at + 1) % asked.length; drawAnswer(); };
function drawTotals() {
  const row = (name, k) => { const said = answers.filter((a) => a[k][1]), ok = said.filter((a) => a[k][2]).length; return `<div class="row"><b>${name}</b>${bar3([[ok, "Correct", "#0b7a3b"], [said.length - ok, "Wrong", "#c4142f"], [answers.length - said.length, "Refused", "#5d6780"]])}</div>`; };
  const bar3 = (p) => seg(p).split('<ul class="key">')[0];
  const el = document.createElement("div"); el.className = "totals";
  el.innerHTML = `<h3>All ${answers.length} questions, ${R.exp4.unanswerable} of them without an answer</h3>${row("Language model alone", "single")}${row("With exact calculation", "math")}${row("With RAG Replay", "replay")}<ul class="key"><li><i style="background:#0b7a3b"></i>Correct</li><li><i style="background:#c4142f"></i>Wrong</li><li><i style="background:#5d6780"></i>Refused</li></ul>`;
  $("qa").after(el);
}
const dial = [1, 1, 1];
function drawConf() {
  const c = R.calibration, names = ["Language check: does the passage support the sentence?", "Number check: is every figure in the evidence?", "Search check: did the search look normal?"];
  $("conf").innerHTML = names.map((n, i) => `<div class="dial"><label for="d${i}">${n}</label><output id="o${i}"></output><input type="range" id="d${i}" min="0" max="1" step="${i === 1 ? 1 : 0.01}" value="${dial[i]}"></div>`).join("") + '<div id="verd"></div>';
  const show = () => { const p = E.confidence(c, dial); dial.forEach((v, i) => { $(`o${i}`).textContent = i === 1 ? (v ? "yes" : "no") : v.toFixed(2); });
    $("verd").innerHTML = `<b>Confidence ${p.toFixed(3)}: ${dial[1] === 0 || p < c.low ? "withheld" : "released, marked for review"}</b><div class="meter ${p < c.low ? "hot" : ""}"><i style="width:${p * 100}%"></i><b data-t="released from ${c.low.toFixed(2)}" style="left:${c.low * 100}%"></b></div><p class="note">Even with perfect checks this model reaches only ${c.highest_confidence.toFixed(3)}. In calibration, the checks could barely tell its right answers from its wrong ones.</p>`; };
  $("conf").oninput = (e) => { dial[+e.target.id.slice(1)] = +e.target.value; show(); };
  show();
}

// ------------------------------------------------------------------------------------------ safeguards
let log = [];
async function record(actor, action, subject, detail) {
  const e = { at: new Date().toISOString().slice(0, 19) + "Z", actor, action, subject, detail, prev: log.at(-1)?.hash || "0".repeat(64) };
  e.hash = await E.digest(e.prev, e); e.original = detail; log.push(e); drawLog();
}
async function drawLog(keep) {
  const broken = await E.firstBroken(log);
  if (!keep) $("log").innerHTML = log.map((e, i) => `<li><span><b>${esc(words(e.action.toLowerCase()))}</b> ${esc(e.subject)}, by ${esc(e.actor)}</span><input id="log${i}" data-i="${i}" value="${esc(e.detail)}" aria-label="Detail of entry ${i + 1}"><small>hash ${e.hash.slice(0, 16)}… follows ${e.prev.slice(0, 8)}…</small><span class="state"></span></li>`).join("");
  [...$("log").children].forEach((li, i) => { const bad = broken >= 0 && i >= broken; li.classList.toggle("broken", bad); li.querySelector(".state").textContent = bad ? (i === broken ? "Changed after it was written" : "No longer proven") : "Intact"; });
}
$("log").oninput = (e) => { log[e.target.dataset.i].detail = e.target.value; drawLog(true); };
$("restore").onclick = () => { for (const e of log) e.detail = e.original; drawLog(); };
const drawMask = () => { $("masked").innerHTML = esc(E.mask($("pii").value).text).replace(/\[([A-Z_]+)\]/g, "<mark>[$1]</mark>").replaceAll("&#91;", "["); };
const drawInj = () => { const h = E.injections($("inj").value); $("injout").innerHTML = h.length ? `<p class="say">Reported to the reviewer: <q>${h.map(esc).join("</q>, <q>")}</q>. The audit result does not change.</p>` : '<p class="say">Nothing suspicious found.</p>'; };
$("pii").oninput = drawMask; $("inj").oninput = drawInj;

// ------------------------------------------------------------------------------------------ results
const bars = (rows, max, fmt) => `<dl class="bars">${rows.map(([n, v, hi]) => `<dt>${n}</dt><dd class="${hi ? "hi" : ""}"><i style="width:calc((100% - 66px) * ${v / max})"></i>${fmt(v)}</dd>`).join("")}</dl>`;
function drawResults() {
  const { exp1, exp2, exp3, exp4 } = R, s = exp1.synthetic, q = exp2.corpus, m = exp3.methods, o = exp4.overall, ci = (g, k = 1, d = 1) => `[${g.map((v) => (v * k >= 0 ? "+" : "") + (v * k).toFixed(d)).join(", ")}]`;
  const item = (name, ask, verd, kind, text, chart, file) => `<article class="exp"><div><h3>${ask}</h3><p class="verd ${kind}">${icon(kind)}${verd}</p><p>${text}</p><p><a href="https://github.com/aparijit05072004/proofcell-ai/blob/main/reports/${file}">Report on ${name}</a></p></div><div>${chart}</div></article>`;
  $("exps").innerHTML =
    item("anomaly detection", "Does a trained model find what rules cannot?", "Supported", "good", `On ${exp3.n} invoices of unknown suppliers, the F1 score rises by ${exp3.gain.mean.toFixed(2)} ${ci(exp3.gain.ci95, 1, 2)}. The rules never raise a false alarm, but see only contradictions.`, `<b>F1 score, higher is better</b>${bars([["Rules", m.rules.f1], ["Isolation Forest", m.iforest.f1], ["Rules and XGBoost", m["rules+xgboost"].f1, 1]], 1, (v) => v.toFixed(3))}`, "phase5_anomaly_report.md") +
    item("retrieval", "Does combined search beat plain semantic search?", "Supported, narrowly", "good", `On ${exp2.questions.toLocaleString("en")} report questions it does. But old-fashioned keyword search alone was better still, and the expensive reranker added nothing, so it is switched off.`, `<b>Right passage among the first five results</b>${bars([["Semantic, fixed pieces", q.fixed_dense["recall@5"]], ["Semantic, by structure", q.structure_dense["recall@5"]], ["Keywords (BM25)", q.structure_bm25["recall@5"]], ["Combined", q.structure_rrf["recall@5"]], ["Combined, reranked (proposed)", q.structure_rrf_rerank["recall@5"], 1]], 0.7, (v) => pct(v))}`, "phase6_retrieval_report.md") +
    item("the denoiser", "Does a learned denoiser improve text recognition?", "Not supported", "bad", `It reads far more figures than the classic method. But the hypothesis named the character error rate, and that did not change reliably: ${(exp1.versus_threshold.synthetic_cer.delta * 100).toFixed(1)} points ${ci([exp1.versus_threshold.synthetic_cer.ci_low, exp1.versus_threshold.synthetic_cer.ci_high], 100)}.`, `<b>Figures read correctly</b>${bars([["No clean-up", s.none.numeric_recall], ["Classic threshold", s.threshold.numeric_recall], ["Learned denoiser", s.ssl_dae.numeric_recall, 1]], 1, (v) => pct(v))}<b>Characters read wrongly, lower is better</b>${bars([["No clean-up", s.none.cer], ["Classic threshold", s.threshold.cer], ["Learned denoiser", s.ssl_dae.cer, 1]], 1, (v) => pct(v))}`, "phase4_ssl_dae_report.md") +
    item("RAG Replay", "Does RAG Replay make written answers trustworthy?", "Not supported", "bad", `Wrong answers almost vanish, but only because it refuses ${pct(o.replay.abstained_on_answerable, 0)} of the questions it could answer. Exact calculation alone helped: ${Math.abs(exp4.math_vs_single.hallucination_rate.difference * 100).toFixed(1)} points fewer wrong answers.`, `<b>Wrong answers among ${exp4.questions} questions</b>${bars([["Language model alone", o.single.hallucination_rate], ["Exact calculation", o.math.hallucination_rate], ["RAG Replay", o.replay.hallucination_rate, 1]], 1, (v) => pct(v))}<b>Answerable questions refused</b>${bars([["Language model alone", o.single.abstained_on_answerable], ["Exact calculation", o.math.abstained_on_answerable], ["RAG Replay", o.replay.abstained_on_answerable, 1]], 1, (v) => pct(v))}`, "phase9_rag_replay_report.md") +
    `<article class="exp"><div><h3>What comes next</h3></div><div><p>A follow-up is running. Every question is answered several times, independently, and an answer counts only if the attempts agree. It uses new questions from companies that were not used for tuning, and its result will be published either way.</p></div></article>`;
}

// ------------------------------------------------------------------------------------------ how it works
const FLOW = [["Auditing an invoice, without any language model", [["Read", "PDF, spreadsheet and scan become one format. A value without a page position or cell address is rejected, so every figure can be traced back."], ["Check the evidence", "Two text recognisers read each scan. If they disagree on a value that matters, the finding is held back and the value is named."], ["Match", "Work order, measurement book and invoice are compared line by line with exact decimal arithmetic. Every step is stored."], ["Compare with the past", "XGBoost scores 19 features, such as rate against market and quantity against history. Its reasons are shown as SHAP values. It can only advise."], ["Decide", "A second person approves, rejects or asks for evidence. The person who ran the audit cannot decide it. Each step goes into the hash-chained log."]]],
  ["Answering a free question, with a language model on a leash", [["Search", "Keyword search and semantic search are fused. Passages follow the structure of the document, so table rows keep their headers."], ["Draft", "The model must quote first, then propose calculations, then answer. Python does the arithmetic."], ["Verify", "Every figure must stand in a cited passage or come from a checked calculation that fits the question. A second model tests the wording."], ["Replay", "If a check fails, the cause is diagnosed and the retry fixes that cause: search wider, read the whole page, correct the operation. At most twice."], ["Answer or withhold", "Only a calibrated confidence above the break-even point is released. Otherwise the system says what is missing."]]]];
function drawFlow() {
  $("flow").innerHTML = FLOW.map(([t, steps], y) => `<div><h3>${t}</h3><ol>${steps.map(([n], x) => `<li><button data-y="${y}" data-x="${x}" aria-pressed="${!y && x === 2}">${n}</button></li>`).join("")}</ol></div>`).join("") + `<p class="tell" id="tell" aria-live="polite">${FLOW[0][1][2][1]}</p>`;
  $("flow").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; for (const x of $("flow").querySelectorAll("button")) x.setAttribute("aria-pressed", x === b); $("tell").textContent = FLOW[b.dataset.y][1][b.dataset.x][1]; };
}
$("copy").onclick = async () => { try { await navigator.clipboard.writeText($("cmd").textContent); $("copy").textContent = "Copied"; } catch { getSelection().selectAllChildren($("cmd")); $("copy").textContent = "Press Ctrl+C"; } setTimeout(() => { $("copy").textContent = "Copy"; }, 2000); };
const links = [...document.querySelectorAll("nav a")], spy = new IntersectionObserver((es) => { for (const e of es) if (e.isIntersecting) for (const a of links) a.classList.toggle("on", a.hash === `#${e.target.id}`); }, { rootMargin: "-40% 0px -55%" });
document.querySelectorAll("main section[id]").forEach((s) => spy.observe(s));

// ------------------------------------------------------------------------------------------ start
drawFlow(); drawMask(); drawInj();
try {
  [cases, model, passages, wallRows, answers, R] = await Promise.all(["cases", "model", "passages", "wall", "answers", "results"].map(load));
  drawDesk();
  base = cases.find((c) => c.id === "PC-0023"); state = Lab.start(base); trick = "qty"; Lab.TRICKS[0].do(state, model); drawTricks(); drawSheet(); drawJudges();
  drawScans(R);
  tabs($("wallmode"), [["rules", "Rules only"], ["both", "Rules and model"]], view.mode, (k) => { view.mode = k; drawWall(); });
  tabs($("wallsplit"), [["test", "75 test cases"], ["all", "All 500"]], view.split, (k) => { view.split = k; drawWall(); }); drawWall();
  bm25 = new E.BM25(passages.map((p) => `${p.case} | ${p.doc}${p.section ? ` | ${p.section}` : ""}\n${p.text}`)); $("hints").innerHTML = `Try: ${HINTS.map((h) => `<button type="button">${h}</button>`).join("")}`; search($("q").value);
  const pick = (k) => { asked = answers.filter(FILTER[k][1]).sort((a, b) => b.answerable - a.answerable); at = 0; drawAnswer(); };
  tabs($("askfilter"), Object.entries(FILTER).map(([k, [n]]) => [k, n]), "wrong", pick); pick("wrong"); drawTotals(); drawConf(); drawResults();
  await record("system", "AUDIT_STARTED", "PC-0001", "3 documents read, 0 earlier invoices");
  await record("auditor", "AUDIT_FINISHED", "PC-0001", "Calculation discrepancy, INR 200000.00");
  await record("reviewer", "APPROVED", "PC-0001", "Measured quantity confirmed on site");
} catch (e) {
  console.error(e);
  for (const id of ["page", "judges", "blocks", "exps"]) $(id).textContent = "The data could not be loaded. Please reload the page.";
}
