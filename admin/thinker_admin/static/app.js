// Thinker admin page: fetches /api/catalog and renders it. All data is inserted as text (never as HTML).
"use strict";

let DATA = null;
const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v; else n.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== "") n.append(c instanceof Node ? c : String(c));
  return n;
}

const num = (v) => (v === null || v === undefined ? "—" : Number(v).toLocaleString());
const usd = (v) => (v === null || v === undefined ? "—" : "$" + Number(v).toLocaleString(undefined,
  { minimumFractionDigits: Number.isInteger(Number(v)) ? 0 : 2, maximumFractionDigits: 4 }));
const day = (iso) => (iso ? iso.slice(0, 10) : "—");

function fact(label, value, wide) {
  return el("div", { class: wide ? "wide" : null }, el("dt", {}, label), el("dd", {}, value));
}

const TIER_ORDER = ["batch", "flex", "priority", "fast", "ultrafast", "ultrafast_promotion"];
const tierLabel = (t) => t.charAt(0).toUpperCase() + t.slice(1).replace(/_/g, " ");
const minutes = (d) => parseInt(d, 10) * (d.endsWith("h") ? 60 : 1);
const writes = (w) => (w && Object.keys(w).length
  ? Object.entries(w).sort((a, b) => minutes(a[0]) - minutes(b[0])).map(([d, v]) => usd(v) + " (" + d + ")").join(", ")
  : "—");
const tokensK = (n) => (n >= 1000 ? Math.round(n / 1000) + "K" : String(n));

// One row per price block (standard, then each tier); a long-context price is a row of its own under it.
function priceTable(pr) {
  const tiers = pr.tiers || {};
  const names = Object.keys(tiers).sort((a, b) =>
    ((TIER_ORDER.indexOf(a) + 1) || 99) - ((TIER_ORDER.indexOf(b) + 1) || 99) || a.localeCompare(b));
  const rows = [];
  const add = (label, b, cls) => {
    rows.push(el("tr", { class: cls || null }, el("th", { scope: "row" }, label), el("td", {}, usd(b.input_per_1m)),
      el("td", {}, usd(b.output_per_1m)), el("td", {}, usd(b.cached_input_per_1m)), el("td", {}, writes(b.cache_write_per_1m))));
    if (b.long_context)
      add("↳ prompt > " + tokensK(b.long_context.above_input_tokens), b.long_context, "sub");
  };
  add("Standard", pr);
  for (const t of names) add(tierLabel(t), tiers[t]);
  return el("div", { class: "prices" }, el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "Per 1M"), el("th", {}, "Input"), el("th", {}, "Output"),
      el("th", {}, "Cached"), el("th", {}, "Cache write"))),
    el("tbody", {}, rows)));
}

function reasoning(md) {
  const levels = md.reasoning_efforts || [];
  if (!levels.length) return md.reasoning_default ? "default " + md.reasoning_default : "not published";
  return levels.map((l) => (l === md.reasoning_default ? l + " (default)" : l)).join(", ");
}

function priceConditions(pr) {
  const out = (pr.conditions || []).map((c) => "Standard: " + c);
  for (const [t, b] of Object.entries(pr.tiers || {}))
    for (const c of b.conditions || []) out.push(tierLabel(t) + ": " + c);
  return out;
}

function card(m) {
  const md = m.metadata || {};
  const pr = md.pricing;
  const chips = el("div", { class: "chips" },
    el("span", { class: "chip" }, m.provider),
    md.metadata_status ? el("span", { class: "chip" + (md.metadata_status === "verified" ? " ok" : "") }, "metadata " + md.metadata_status) : null,
    md.access_status ? el("span", { class: "chip" }, "access " + md.access_status) : null,
    ...m.flags.map((f) => el("span", { class: "chip warn" }, f)));

  const facts = el("dl", { class: "facts" },
    fact("Context", num(md.context_window_tokens)),
    fact("Max input", num(md.max_input_tokens)),
    fact("Max output", num(md.max_output_tokens)),
    fact("Fetched", day(md.fetched_at)),
    fact("Reasoning", m.metadata ? reasoning(md) : "—", true),
    md.resolved_model && md.resolved_model !== m.model ? fact("Resolves to", md.resolved_model, true) : null);
  const prices = pr ? priceTable(pr) : el("p", { class: "meta" }, m.metadata ? "Price unknown (not published)" : "No catalog price");

  const routes = m.routes.length
    ? el("ul", { class: "routes" }, m.routes.map((r) => el("li", {},
        el("code", {}, r.call_id),
        el("div", { class: "meta" },
          [r.adapter, r.payload_style, r.reasoning_effort ? "effort " + r.reasoning_effort : null,
           "limits " + num(r.max_input_tokens) + " in / " + num(r.max_output_tokens) + " out",
           "price " + usd(r.price_input_per_1m) + " / " + usd(r.price_output_per_1m) + " per 1M",
           r.aliases.length ? "aliases " + r.aliases.join(", ") : null].filter(Boolean).join(" · ")))))
    : el("p", { class: "meta" }, "No route uses this model yet.");

  const more = [];
  const conds = pr ? priceConditions(pr) : [];
  if (conds.length)
    more.push(el("details", {}, el("summary", {}, "Price conditions (" + conds.length + ")"),
      el("ul", {}, conds.map((c) => el("li", {}, c)))));
  if (md.warnings && md.warnings.length)
    more.push(el("details", {}, el("summary", {}, "Warnings (" + md.warnings.length + ")"),
      el("ul", {}, md.warnings.map((w) => el("li", {}, w)))));
  if (md.sources && md.sources.length)
    more.push(el("details", {}, el("summary", {}, "Sources (" + md.sources.length + ")"),
      el("ul", {}, md.sources.map((s) => el("li", {},
        /^https:\/\//.test(s.url) ? el("a", { href: s.url, target: "_blank", rel: "noopener noreferrer" }, s.url) : s.url,
        " — " + s.kind)))));
  const capsList = [...new Set(m.routes.flatMap((r) => r.caps))];
  if (capsList.length || md.capabilities)
    more.push(el("details", {}, el("summary", {}, "Capabilities"),
      capsList.length ? el("div", { class: "chips" }, capsList.map((c) => el("span", { class: "chip" }, c))) : null,
      md.capabilities ? el("pre", {}, JSON.stringify(md.capabilities, null, 2)) : null));

  return el("article", { class: "card" }, el("h3", {}, m.model), chips, facts, prices, el("div", {}, routes), ...more);
}

function matches(m, q) {
  if (!q) return true;
  const hay = [m.provider, m.model, ...m.routes.flatMap((r) => [r.call_id, ...r.aliases])].join(" ").toLowerCase();
  return q.toLowerCase().split(/\s+/).every((t) => hay.includes(t));
}

function render() {
  const main = $("main");
  main.replaceChildren();
  if (!DATA) return;
  const q = $("q").value.trim(), prov = $("provider").value, onlyFlagged = $("flagged").checked;
  const shown = DATA.models.filter((m) => (!prov || m.provider === prov) && (!onlyFlagged || m.flags.length) && matches(m, q));
  if (!shown.length) { main.append(el("p", { class: "empty" }, "No models match.")); return; }
  const byProvider = new Map();
  for (const m of shown) { if (!byProvider.has(m.provider)) byProvider.set(m.provider, []); byProvider.get(m.provider).push(m); }
  for (const [name, list] of byProvider) {
    main.append(el("h2", { class: "prov" }, name, el("small", {}, list.length + (list.length === 1 ? " model" : " models"))),
      el("div", { class: "grid" }, list.map(card)));
  }
}

function header() {
  const flagged = DATA.models.filter((m) => m.flags.length).length;
  const stat = (label, value, warn) => el("div", { class: warn ? "warn" : null }, el("dt", {}, label), el("dd", {}, value));
  $("stats").replaceChildren(
    stat("Providers", DATA.providers.length), stat("Models", DATA.models.length),
    stat("Routes", DATA.registry.routes), stat("Registered", DATA.catalog.models), stat("Issues", flagged, flagged > 0));
  $("source").textContent = "Registry " + DATA.registry.path + " · catalog " + DATA.catalog.path;
  const sel = $("provider"), keep = sel.value;
  sel.replaceChildren(el("option", { value: "" }, "All providers"),
    ...DATA.providers.map((p) => el("option", { value: p.name }, p.name + " (" + p.models + ")")));
  sel.value = DATA.providers.some((p) => p.name === keep) ? keep : "";
  $("foot").replaceChildren(
    "Loaded " + DATA.generated_at + " · registry sha256 " + DATA.registry.sha256.slice(0, 12) +
    (DATA.catalog.revision ? " · catalog revision " + DATA.catalog.revision.slice(0, 12) : "") +
    (DATA.catalog.error ? " · catalog: " + DATA.catalog.error : ""));
}

async function load() {
  try {
    const r = await fetch("/api/catalog", { cache: "no-store" });
    const body = await r.json();
    if (!r.ok) throw new Error(body.error || r.statusText);
    DATA = body;
    header();
    render();
  } catch (e) {
    $("main").replaceChildren(el("p", { class: "error" }, "Could not load the catalog: " + e.message));
  }
}

$("q").addEventListener("input", render);
$("provider").addEventListener("change", render);
$("flagged").addEventListener("change", render);
$("reload").addEventListener("click", load);
load();
