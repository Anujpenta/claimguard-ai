"use strict";
/* ClaimGuard reviewer workbench. No dependencies and no outside requests.
   Data only ever enters the page as text nodes, so claim content cannot run as code. */

const $ = (id) => document.getElementById(id);
const state = {
  config: { demo: false, roles: [], presets: [] },
  key: null, role: null, filter: "ALL", queue: [], queueError: null,
  claimId: null, packet: null, basic: null, claimError: null, tab: 0, timer: null,
  drafts: { rationale: "", amount: "" }, tryAnyway: false,
};

const ROLES = { intake: "Intake", adjuster: "Adjuster", siu_reviewer: "SIU reviewer", admin: "Admin" };
const ROLE_NOTES = {
  adjuster: ["You are an adjuster.", "You can approve or reject low- and medium-risk claims."],
  siu_reviewer: ["You are an SIU reviewer (fraud investigator).", "You can decide any claim, including high-risk ones, and escalate claims to SIU."],
  admin: ["You are an admin.", "You can do everything, including reopening claims that are already decided."],
  intake: ["You are intake (front desk).", "You can send in claims, but the review queue and fraud details are hidden from you."],
};
const ROLE_ORDER = ["adjuster", "siu_reviewer", "admin", "intake"];
const STATUSES = {
  PENDING: ["Received", "neutral"], QUEUED_FOR_PROCESSING: ["Ready to submit", "neutral"],
  SUBMITTED: ["Being assessed", "accent"], PENDING_HUMAN_APPROVAL: ["Awaiting approval", "accent"],
  NEEDS_REDACTION_REVIEW: ["Redaction review", "warning"], ESCALATED_TO_SIU: ["With SIU", "warning"],
  APPROVED: ["Approved", "good"], REJECTED: ["Rejected", "critical"],
};
const QUEUE_STATUSES = ["PENDING_HUMAN_APPROVAL", "NEEDS_REDACTION_REVIEW", "ESCALATED_TO_SIU", "APPROVED", "REJECTED"];
const RISK = { LOW: ["Low risk", "good"], MEDIUM: ["Medium risk", "warning"], HIGH: ["High risk", "critical"] };
const PRIORITY = { URGENT: "Urgent", ELEVATED: "Elevated", NORMAL: "Normal" };
const ACTIONS = {
  NO_FRAUD_FLAGS: ["No fraud flags", "good", "No fraud rule fired. This says nothing about cover."],
  REVIEW: ["Review the flags", "warning", "Check the rules below before deciding."],
  ESCALATE_SIU: ["Escalate to SIU", "critical", "Needs an SIU reviewer or admin."],
};
const VERDICTS = {
  LIKELY_COVERED: ["Likely covered", "good"], PARTIALLY_COVERED: ["Partly covered", "warning"],
  LIKELY_EXCLUDED: ["Likely excluded", "critical"],
  INSUFFICIENT_POLICY_EVIDENCE: ["Insufficient policy evidence", "neutral"],
};
const MODES = {
  REPLAY: "REPLAY (Offline Free)", LIVE: "LIVE", FAKE: "FAKE (test stand-in)", NOT_CALLED: "NOT CALLED",
};
const REASONS = {
  possible_prompt_injection: "The claim contains instructions aimed at the AI, so it was not sent.",
  no_recording: "Offline mode has recorded answers only for the ready-made scenarios. This text has none, so a person decides without AI advice.",
  unreadable_attachment: "A document could not be read.",
  policy_not_active: "The policy is not active.",
  incident_outside_policy_dates: "The incident is outside the policy dates.",
  claim_type_does_not_match_policy: "The claim type does not match the policy.",
  gemini_api_key_missing: "Live mode is on, but no API key is configured.",
  possible_pii: "Personal data may remain in the text, so it was not sent.",
  policy_not_indexed: "This policy has not been indexed for the current AI provider.",
};
const RULES = {
  EARLY_LOSS_30D: "Loss soon after the policy started", THRESHOLD_PROXIMITY: "Amount just under an approval limit",
  DUPLICATE_INVOICE_OR_FILE: "Bill already used on another claim", CROSS_DOC_MISMATCH: "Bill does not match the claim",
  POLICY_INACTIVE_OR_OUT_OF_RANGE: "Policy inactive or date out of range", TRIAGE_ERROR: "A fraud check failed",
};
const PHASES = {
  intake: "Intake", redaction: "Redaction", triage: "Fraud triage", mcp: "MCP evidence",
  adjudication: "AI check", human_decision: "Human review",
};
const ICONS = {
  good: "M3 8.5 6.5 12 13 4.5", warning: "M8 2 14.5 13.5h-13zM8 6.5v3M8 11.6v.1",
  critical: "M8 1.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM5.8 5.8l4.4 4.4M10.2 5.8l-4.4 4.4",
  neutral: "M3.5 8h9", accent: "M8 1.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM8 4.5V8l2.5 1.5",
  lock: "M4 7.5h8v6H4zM5.5 7.5V5a2.5 2.5 0 0 1 5 0v2.5",
};

/* ---------- Helpers ---------- */

function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "class") node.className = value;
    else if (name === "value") node.value = value;
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(svg.namespaceURI, "path");
  for (const [k, v] of Object.entries({ d: ICONS[name], fill: "none", stroke: "currentColor", "stroke-width": "1.8", "stroke-linecap": "round", "stroke-linejoin": "round" })) path.setAttribute(k, v);
  svg.append(path);
  return svg;
}
const badge = ([label, tone, mark]) => h("span", { class: `badge ${tone}` }, icon(mark || tone), label);
const money = (value) => Number(value).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const day = (value) => new Date(`${value}T00:00`).toLocaleDateString(undefined, { dateStyle: "medium" });
const time = (value) => new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "medium" });
const words = (value) => String(value).toLowerCase().replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase())
  .replace(/\bdob\b/i, "Date of birth").replace(/\b(pii|siu|id|ai|mcp|sha256|usd)\b/gi, (w) => w.toUpperCase());
const typeName = (value) => `${words(value)} claim`;
const inProgress = (status) => status === "SUBMITTED" || status === "PENDING";
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}
async function api(path, { method = "GET", body, headers = {} } = {}) {
  const all = { "X-Client-ID": "workbench", ...headers };
  if (state.key) all["X-API-Key"] = state.key;
  if (body && !(body instanceof FormData)) { all["Content-Type"] = "application/json"; body = JSON.stringify(body); }
  for (let attempt = 0; ; attempt++) {
    let response;
    try { response = await fetch(path, { method, body, headers: all }); }
    catch { throw new ApiError(0, "The API is not reachable. Check that Docker Desktop is running."); }
    if (response.status === 429 && attempt < 5) {
      await pause(1000 * Number(response.headers.get("Retry-After") || 1));
      continue;
    }
    const data = await response.json().catch(() => ({}));
    if (response.ok) return data;
    const detail = Array.isArray(data.detail)
      ? data.detail.map((e) => `${e.loc.slice(1).join(".") || "request"}: ${e.msg}`).join("; ")
      : data.detail || "Request failed";
    throw new ApiError(response.status, detail);
  }
}
function explain(error) {
  const who = state.role ? ROLES[state.role] : "This key";
  if (error.status === 401) return `401 Unauthorized: ${error.message}. Pick a role or paste a valid key.`;
  if (error.status === 403) return `403 Forbidden: ${who} may not do this. ${error.message}.`;
  return error.status ? `${error.status}: ${error.message}` : error.message;
}
function banner(message, tone = "good") {
  $("banner").replaceChildren(message ? h("div", { class: `banner ${tone === "good" ? "" : "error"}` },
    icon(tone === "good" ? "good" : "critical"), h("span", null, message),
    h("button", { class: "link", type: "button", onclick: () => banner("") }, "Dismiss")) : "");
  if (message) $("workspace").scrollTo({ top: 0 });
}
const fail = (error) => {
  if (!(error instanceof ApiError)) throw error;
  banner(explain(error), "error");
};

/* Show surrogate tokens as chips. Pointing at one marks the same person or value everywhere. */
function withTokens(text) {
  return String(text).split(/([A-Z_]+#[0-9A-F]{12})/).map((part, i) => i % 2
    ? h("span", { class: "token", "data-token": part, title: "Surrogate token. The original is in the encrypted vault." }, part)
    : part);
}
function linkTokens(event) {
  const token = event.target.closest?.("[data-token]")?.dataset.token;
  document.querySelectorAll("[data-token]").forEach((el) => el.classList.toggle("linked", el.dataset.token === token));
}

/* ---------- Session ---------- */

function renderSession() {
  const switcher = $("role-switcher");
  const roles = ROLE_ORDER.map((role) => state.config.roles.find((r) => r.role === role)).filter(Boolean);
  switcher.hidden = roles.length === 0;
  switcher.replaceChildren(...roles.map((r) => h("button", {
    type: "button", "aria-pressed": String(state.key === r.key), onclick: () => signIn(r.key, r.role),
  }, ROLES[r.role])));
  const note = $("role-note");
  const [who, what] = ROLE_NOTES[state.role] || ["You are using your own API key.", "The API decides what it may do."];
  note.hidden = !state.key;
  note.replaceChildren(h("strong", null, who), ` ${what}`);
}
/* Mirrors the API's rules, to explain them up front. The API enforces them either way. */
function mayDo(action, { risk_band: risk, status }) {
  if (!state.role || state.role === "admin") return true;
  if (action === "reopen") return false;
  if (action === "override") return state.role === "adjuster";
  if (state.role === "siu_reviewer") return true;
  return state.role === "adjuster" && action !== "ESCALATED_TO_SIU" && risk !== "HIGH" && status !== "ESCALATED_TO_SIU";
}
async function signIn(key, role) {
  state.key = key;
  state.role = role;
  state.tryAnyway = false;
  if (role) sessionStorage.setItem("role", role);
  renderSession();
  banner("");
  await Promise.all([loadQueue(), state.claimId && loadClaim()]);
}

/* ---------- Queue ---------- */

async function loadQueue() {
  try {
    const query = QUEUE_STATUSES.map((s) => `status=${s}`).join("&");
    const claims = await api(`/review-queue?${query}&limit=200`);
    const closed = (c) => c.status === "APPROVED" || c.status === "REJECTED";
    state.queue = claims.sort((a, b) => closed(a) - closed(b)); // Open work first, else in API order.
    state.queueError = null;
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    state.queue = [];
    state.queueError = explain(error);
  }
  renderQueue();
}
function renderQueue() {
  const count = (s) => state.queue.filter((c) => s === "ALL" || c.status === s).length;
  $("filters").replaceChildren(...["ALL", ...QUEUE_STATUSES].map((s) => h("button", {
    class: "chip", type: "button", "aria-pressed": String(state.filter === s),
    onclick: () => { state.filter = s; renderQueue(); },
  }, `${s === "ALL" ? "All" : STATUSES[s][0]} ${count(s)}`)));
  const shown = state.queue.filter((c) => state.filter === "ALL" || c.status === state.filter);
  $("queue-list").replaceChildren(...(shown.length ? shown.map(queueItem) : [h("li", { class: "empty" },
    state.queueError || (state.queue.length ? "No claims with this status." : "No claims yet. The demo claims load within a minute of the first start."))]));
}
function queueItem(claim) {
  return h("li", null, h("button", {
    class: "queue-item", type: "button", "aria-current": String(claim.claim_id === state.claimId),
    onclick: () => { $("queue").classList.remove("open"); $("queue-toggle").setAttribute("aria-expanded", "false"); openClaim(claim.claim_id); },
  },
  h("span", { class: "row between" }, h("strong", null, typeName(claim.claim_type)), h("span", { class: "amount" }, money(claim.claimed_amount))),
  h("span", { class: "row" }, claim.risk_band ? badge(RISK[claim.risk_band]) : badge(["Not scored", "neutral"]),
    claim.queue_priority && claim.queue_priority !== "NORMAL" && h("span", { class: "badge" }, PRIORITY[claim.queue_priority])),
  h("span", { class: "small-text" }, claim.verdict ? `AI: ${VERDICTS[claim.verdict][0]}` : "AI: no verdict"),
  h("span", { class: "row between small-text muted" }, h("span", null, `${claim.policy_id}, ${claim.claim_id.slice(0, 8)}`), h("span", null, STATUSES[claim.status][0]))));
}

/* ---------- Claim ---------- */

async function openClaim(id) {
  Object.assign(state, { claimId: id, packet: null, basic: null, claimError: null, tab: 0, drafts: { rationale: "", amount: "" }, tryAnyway: false });
  banner("");
  renderQueue();
  await loadClaim();
}
async function loadClaim() {
  clearTimeout(state.timer);
  const id = state.claimId;
  let packet = null, basic = null, claimError = null;
  try {
    packet = await api(`/claims/${id}/packet`);
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    claimError = explain(error);
    if (error.status === 403 || error.status === 401) basic = await api(`/claims/${id}`).catch(() => null);
  }
  if (id !== state.claimId) return; // Another claim was opened meanwhile.
  Object.assign(state, { packet, basic, claimError });
  renderClaim();
  const status = (packet || basic)?.status;
  if (inProgress(status)) state.timer = setTimeout(async () => { await loadClaim(); if (!inProgress((state.packet || state.basic)?.status)) loadQueue(); }, 700);
}
function renderClaim() {
  const claim = state.packet || state.basic;
  if (!claim) {
    $("claim").replaceChildren(h("div", { class: "empty" }, h("h1", null, state.claimError ? "Claim not available" : "Select a claim"),
      h("p", null, state.claimError || "Choose a claim from the review queue, or create a new one.")));
    return;
  }
  // Keep the keyboard focus and caret when a refresh replaces the form.
  const focused = document.activeElement?.id;
  $("claim").replaceChildren(
    claimHeader(claim),
    stages(claim),
    state.packet ? verdicts(state.packet) : "",
    state.packet
      ? h("div", { class: "panels" }, evidencePanel(state.packet), policyPanel(state.packet), reviewPanel(state.packet))
      : h("div", { class: "panels" }, basicPanel(claim)),
  );
  if (focused && $("claim").contains($(focused))) $(focused).focus();
}
function claimHeader(claim) {
  return h("div", { class: "claim-head" },
    h("div", null,
      h("div", { class: "row" }, h("h1", null, `${typeName(claim.claim_type)}, ${money(claim.claimed_amount)}`), badge(STATUSES[claim.status])),
      h("div", { class: "meta" }, h("span", null, `Policy ${claim.policy_id}`), h("span", null, `Incident ${day(claim.incident_date)}`),
        h("span", { class: "mono" }, claim.claim_id))),
    h("div", { class: "actions" },
      h("span", { class: "badge accent", title: "Only the worker holds the vault key. This page and the API cannot decrypt personal data." }, icon("lock"), "PII Vault Locked (Worker-Only Key)"),
      h("button", { class: "button small", type: "button", onclick: () => openAudit(`/claims/${claim.claim_id}/audit`, "Audit replay") }, "Audit replay")));
}
function stages(claim) {
  const events = state.packet?.review.audit_events || [];
  const last = (test) => events.findLast(test);
  // After a resubmit, only what happened since then counts.
  const since = last((e) => e.event_type === "CLAIM_SUBMITTED")?.event_id || 0;
  const triage = last((e) => e.event_type === "TRIAGE_COMPLETED" && e.event_id > since);
  const checked = last((e) => e.stage === "adjudication" && e.details.status && e.event_id > since);
  const decided = ["APPROVED", "REJECTED"].includes(claim.status);
  const redacted = claim.redacted_narrative ?? claim.evidence?.redacted_narrative;
  const review = claim.status === "NEEDS_REDACTION_REVIEW";
  const steps = [
    ["Intake", "done", "Received"],
    ["Redaction", review ? "stopped" : redacted ? "done" : "wait", review ? "Needs a person" : redacted ? "Data vaulted" : "Waiting"],
  ];
  if (state.packet) {
    steps.push(
      ["Triage and MCP", triage ? "done" : "wait", triage ? `Score ${triage.details.risk_score}, ${triage.details.mcp_tool_calls.length} lookups` : "Waiting"],
      ["AI check", !checked ? "wait" : checked.details.status === "ADJUDICATED" ? "done" : "stopped", !checked ? "Waiting" : checked.details.status === "ADJUDICATED" ? "Answered with citations" : "Passed to a person"],
      ["Human gate", decided ? "done" : claim.status === "PENDING_HUMAN_APPROVAL" || claim.status === "ESCALATED_TO_SIU" ? "stopped" : "wait", STATUSES[claim.status][0]],
    );
  }
  let active = inProgress(claim.status);
  return h("ol", { class: "stages", "aria-label": "Processing stages" }, steps.map(([name, how, note]) => {
    let kind = how;
    if (how === "wait") { kind = active ? "active" : "todo"; active = false; }
    return h("li", { class: kind }, h("strong", null, icon({ done: "good", stopped: "warning", active: "accent", todo: "neutral" }[kind]), name),
      h("span", null, kind === "active" ? "Working" : note));
  }));
}
function verdicts(packet) {
  const triage = packet.review.latest_assessment;
  const ai = packet.policy.adjudication;
  const [fraud, fraudTone, fraudNote] = triage ? ACTIONS[triage.recommended_action] : ["Not assessed yet", "neutral", ""];
  const [verdict, tone] = ai.verdict ? VERDICTS[ai.verdict] : [ai.outcome ? "No AI verdict" : "Not checked yet", "neutral"];
  const card = (title, label, cardTone, note) => h("div", { class: `verdict-card tone-${cardTone}` }, h("h3", null, title),
    h("p", { class: "big" }, icon(cardTone), label), h("p", { class: "small-text muted" }, note));
  return h("div", { class: "verdicts" },
    card("Fraud recommendation", fraud, fraudTone, fraudNote),
    card("AI policy verdict", verdict, tone, ai.verdict ? "Advice on cover from the policy clauses. A person decides." : REASONS[ai.reason] || (ai.reason ? words(ai.reason) : "")));
}
function panel(title, extra, className, ...sections) {
  return h("article", { class: `panel ${className}` }, h("header", null, h("h2", null, title), extra), sections);
}
function basicPanel(claim) {
  return panel("Claim status", badge(["Restricted view", "neutral"]), "", h("section", null,
    h("p", { class: "note warning" }, `${state.claimError} Fraud flags, decisions and the audit trail are hidden.`),
    h("p", { class: "narrative" }, claim.redacted_narrative ? withTokens(claim.redacted_narrative) : "Not redacted yet.")));
}
function evidencePanel(packet) {
  const { redacted_narrative: text, redaction_summary: summary, attachments } = packet.evidence;
  const chosen = attachments[state.tab];
  return panel("Sanitized claim and documents", null, "",
    h("section", null, h("h3", null, "Claimant's account"),
      h("p", { class: "narrative" }, text ? withTokens(text) : "Not redacted yet."),
      summary.narrative_corrected && h("p", { class: "note" }, "A reviewer corrected this text.")),
    h("section", null, h("h3", null, `Personal data replaced: ${summary.total ?? 0}`),
      h("div", { class: "pills" }, Object.entries(summary.by_type || {}).map(([type, n]) => h("span", { class: "pill" }, `${words(type)} `, h("b", null, n))))),
    h("section", null, h("h3", null, `Documents: ${attachments.length}`),
      attachments.length === 0 && h("p", { class: "muted" }, "No bills attached."),
      attachments.length > 1 && h("div", { class: "tabs", role: "tablist" }, attachments.map((a, i) => h("button", {
        type: "button", role: "tab", "aria-selected": String(i === state.tab), onclick: () => { state.tab = i; renderClaim(); },
      }, a.filename))),
      chosen && [h("p", { class: "small-text muted" }, `${chosen.filename}. ${engineName(chosen.ocr_engine)}`),
        h("div", { class: "document" }, chosen.extracted_text_redacted ? withTokens(chosen.extracted_text_redacted.replace(/\n\s*\n/g, "\n").trim()) : "No text available.")]));
}
function engineName(engine) {
  if (!engine) return "Waiting to be read.";
  if (engine === "failed") return "Could not be read.";
  if (engine.endsWith("human")) return "Text supplied by a reviewer.";
  return { pypdf: "Digital PDF text (pypdf).", tesseract: "Scan read with OCR (OpenCV and Tesseract)." }[engine] || `Read with ${engine}.`;
}
function meter(label, value, max, valueText, ticks = []) {
  const at = (n) => `${Math.min(100, (n / max) * 100)}%`;
  const fill = h("div", { class: "fill" });
  fill.style.width = at(value);
  const place = (node, n) => { node.style.left = at(n); return node; };
  return h("div", { class: "meter" },
    h("div", { class: "track", role: "meter", "aria-label": label, "aria-valuenow": Math.min(value, max), "aria-valuemin": 0, "aria-valuemax": max, "aria-valuetext": valueText },
      fill, ticks.map(([n]) => place(h("span", { class: "tick" }), n))),
    ticks.length > 0 && h("div", { class: "scale", "aria-hidden": "true" }, h("span", null, "0"), ticks.map(([n, name]) => place(h("span", null, `${name} ${n}`), n)), place(h("span", null, String(max)), max)));
}
const facts = (rows) => h("dl", { class: "facts" }, rows.map(([k, v]) => h("div", null, h("dt", null, k), h("dd", null, v))));
function policyPanel(packet) {
  const { adjudication: ai, retrieved_clauses: clauses } = packet.policy;
  const called = ai.provider_mode && ai.provider_mode !== "NOT_CALLED";
  return panel("Policy grounding and AI check", ai.provider_mode && h("span", { class: "badge" }, MODES[ai.provider_mode]), "",
    h("section", null,
      h("div", { class: "row" }, badge(ai.verdict ? VERDICTS[ai.verdict] : [ai.outcome ? "No AI verdict" : "Not checked yet", "neutral"])),
      ai.reasoning && h("p", null, withTokens(ai.reasoning)),
      !ai.verdict && ai.outcome && h("p", { class: "note" }, REASONS[ai.reason] || words(ai.reason || ai.outcome)),
      called && [h("div", { class: "row between" }, h("h3", null, "Model's stated confidence"), h("strong", null, `${Math.round(ai.confidence * 100)}%`)),
        meter("Confidence", ai.confidence * 100, 100, `${Math.round(ai.confidence * 100)}%`)]),
    ai.verdict && h("section", null, facts([["Model", ai.model_name], ["Prompt", ai.prompt_version],
      ["Latency", `${ai.latency_ms} ms`], ["Cost", `$${Number(ai.estimated_cost_usd).toFixed(5)}`]])),
    h("section", null, h("h3", null, `Retrieved clauses: ${clauses.length}`),
      clauses.length === 0 && h("p", { class: "muted" }, !ai.verdict ? "No clauses were retrieved." : called ? "This result is from before clause text was stored. Run the checks again to see it." : "No clause was similar enough to cite."),
      [...clauses].sort((a, b) => b.cited - a.cited).map((c) => h("details", { class: `clause ${c.cited ? "cited" : ""}`, open: c.cited },
        h("summary", null, h("span", { class: "row between" }, h("span", null, h("strong", null, c.clause_id), ` ${c.section_title}`), c.cited ? badge(["Cited", "accent", "good"]) : h("span", { class: "small-text muted" }, "Not cited"))),
        h("p", null, c.content), h("p", { class: "small-text muted" }, `RRF score ${c.rrf_score}, similarity ${c.similarity}`)))));
}
function ruleDetail(hit) {
  const d = hit.detail;
  if (hit.rule === "EARLY_LOSS_30D") return `${d.days_after_policy_start} days after the policy started.`;
  if (hit.rule === "THRESHOLD_PROXIMITY") return `${money(d.claimed_amount)} is in the range ${d.range}.`;
  if (hit.rule === "POLICY_INACTIVE_OR_OUT_OF_RANGE") return `${words(d.reason)}.`;
  if (hit.rule === "CROSS_DOC_MISMATCH") return d.problems.map((p) => p.check === "bill_total" ? `Bills add up to ${money(p.billed)}.` : `Bill is dated ${day(p.bill_date)}.`).join(" ");
  if (hit.rule === "DUPLICATE_INVOICE_OR_FILE") {
    const ids = [...new Set([...d.same_file_claims, ...d.same_invoice_claims])];
    return h("span", null, "Also on: ", ids.map((id, i) => [i ? ", " : "", h("button", { class: "link mono", type: "button", onclick: () => openClaim(id) }, id.slice(0, 8))]));
  }
  return "";
}
function reviewPanel(packet) {
  const { latest_assessment: triage, human_decisions: decisions } = packet.review;
  return panel("Fraud triage and approval", triage && badge(RISK[triage.risk_band]), "review",
    triage && h("section", null,
      h("div", { class: "row between" }, h("h3", null, "Fraud risk score"), h("span", { class: "score" }, triage.risk_score)),
      meter("Fraud risk score", triage.risk_score, 100, `${triage.risk_score}, ${RISK[triage.risk_band][0]}`, [[25, "Medium"], [60, "High"]]),
      triage.triggered_rules.length === 0 && h("p", { class: "muted" }, "None of the five fraud rules fired."),
      triage.triggered_rules.map((hit) => h("div", { class: "rule" },
        h("div", { class: "row between" }, h("strong", null, RULES[hit.rule] || hit.rule), h("span", { class: "row" }, h("span", { class: "amount" }, `+${hit.points}`), badge([words(hit.severity), hit.severity === "HIGH" ? "critical" : "warning"]))),
        h("p", { class: "small-text" }, ruleDetail(hit)), h("p", { class: "mono muted" }, hit.rule)))),
    triage && h("section", null, h("details", { class: "calls" },
      h("summary", null, h("strong", null, `MCP tool calls: ${triage.mcp_tool_calls.length}`)),
      h("ul", null, triage.mcp_tool_calls.map((c) => h("li", null, h("div", { class: "row between" }, h("span", { class: "mono" }, c.tool_name), h("span", { class: "small-text muted" }, `${c.duration_ms} ms`)),
        h("p", { class: "small-text" }, c.result_summary, c.source === "mcp" ? "" : " (MCP unavailable; read directly)")))))),
    decisions.length > 0 && h("section", null, h("h3", null, "Decision history"), decisions.map((d) => h("div", { class: "decision" },
      h("div", { class: "row between" }, badge(STATUSES[d.decision]), d.approved_amount && h("span", { class: "amount" }, money(d.approved_amount))),
      h("p", null, d.rationale), h("p", { class: "small-text muted" }, `${d.actor_id} (${ROLES[d.actor_role]}), ${time(d.created_at)}`)))),
    actionBar(packet));
}

/* ---------- Actions ---------- */

async function act(button, task, done) {
  button.disabled = true;
  try {
    await task();
    state.drafts = { rationale: "", amount: "" };
    await Promise.all([loadClaim(), loadQueue()]);
    banner(done);
  } catch (error) { button.disabled = false; fail(error); }
}
function actionBar(packet) {
  const { claim_id: id, status, risk_band: risk } = packet;
  const post = (action, body) => api(`/claims/${id}/${action}`, { method: "POST", body });
  const submitButton = (label, rerun, primary) => h("button", { class: `button ${primary ? "primary" : "small"}`, type: "button",
    onclick: (e) => act(e.currentTarget, () => post(`submit${rerun ? "?rerun=true" : ""}`), "Submitted. The checks are running.") }, label);

  // A button this role may not use is greyed out, with a way to show the API refusing it.
  const guarded = (action, attrs, label) => h("button", { type: "button", ...attrs, disabled: !state.tryAnyway && !mayDo(action, packet) }, label);
  const refusal = (actions, message) => !actions.every((a) => mayDo(a, packet)) && h("p", { class: "note warning" }, message, " ",
    state.tryAnyway ? "The API will refuse it." : h("button", { class: "link", type: "button", onclick: () => { state.tryAnyway = true; renderClaim(); } }, "Try anyway"));

  if (inProgress(status)) return h("section", null, h("p", { class: "muted" }, "The checks are running. Actions appear when they finish."));
  if (status === "QUEUED_FOR_PROCESSING") return h("section", null, h("h3", null, "Next step"),
    h("p", null, "Submit the claim to run the fraud and policy checks."), h("div", null, submitButton("Submit for assessment", false, true)));
  if (status === "NEEDS_REDACTION_REVIEW") return h("section", null, h("h3", null, "Next step"),
    h("p", null, "The text may still contain personal data, so it was held back from the AI. Correct it, then submit the claim again."),
    refusal(["override"], `${ROLES[state.role]}s cannot correct text. That needs an adjuster or admin.`),
    h("div", null, guarded("override", { class: "button primary", onclick: () => openOverride(packet) }, "Redaction override")));

  const closed = status === "APPROVED" || status === "REJECTED";
  const siu = risk === "HIGH" || status === "ESCALATED_TO_SIU";
  const rationale = h("textarea", { id: "rationale", maxlength: 2000, value: state.drafts.rationale, "aria-describedby": "rationale-help", oninput: (e) => { state.drafts.rationale = e.target.value; } });
  const amount = h("input", { id: "amount", type: "number", min: "0.01", step: "0.01", max: packet.claimed_amount, value: state.drafts.amount, placeholder: packet.claimed_amount, oninput: (e) => { state.drafts.amount = e.target.value; } });
  const withReason = (run) => (event) => {
    if (!rationale.value.trim()) { banner("Write a rationale first. It is stored with the decision.", "error"); rationale.focus(); return; }
    run(event.currentTarget);
  };
  const decide = (decision, done) => withReason((button) => act(button, () => post("decision", {
    decision, rationale: rationale.value, ...(decision === "APPROVED" && amount.value ? { approved_amount: amount.value } : {}),
  }), done));

  return h("section", null, h("h3", null, closed ? "This claim is decided" : "Decide this claim"),
    closed && h("p", null, "It is locked, and earlier decisions stay on record."),
    closed ? refusal(["reopen"], "Only an admin can reopen it.")
      : siu ? refusal(["APPROVED"], `${risk === "HIGH" ? "This claim is high risk" : "This claim is with SIU"}, so it needs an SIU reviewer or admin.`)
        : refusal(["ESCALATED_TO_SIU"], "You can approve or reject this claim. Escalating needs an SIU reviewer or admin."),
    h("div", { class: "field" }, h("label", { for: "rationale" }, "Rationale (required)"), rationale,
      h("span", { id: "rationale-help", class: "small-text muted" }, "Leave out names and contact details.")),
    !closed && h("div", { class: "field" }, h("label", { for: "amount" }, "Approved amount (optional)"), amount),
    h("div", { class: "row" }, closed
      ? guarded("reopen", { class: "button primary", onclick: withReason((b) => act(b, () => post("reopen", { rationale: rationale.value }), "Reopened. Submit it to run the checks again.")) }, "Admin reopen")
      : [guarded("APPROVED", { class: "button primary", onclick: decide("APPROVED", "Approved. Your decision is on record.") }, "Approve"),
        guarded("REJECTED", { class: "button danger", onclick: decide("REJECTED", "Rejected. Your decision is on record.") }, "Reject"),
        status !== "ESCALATED_TO_SIU" && guarded("ESCALATED_TO_SIU", { class: "button", onclick: decide("ESCALATED_TO_SIU", "Escalated to SIU.") }, "Escalate to SIU")]),
    status === "PENDING_HUMAN_APPROVAL" && h("div", null, submitButton("Run the checks again", true, false)));
}

/* ---------- Dialogs ---------- */

function openDialog(title, ...body) {
  const dialog = $("dialog");
  dialog.replaceChildren(h("div", { class: "dialog-head" }, h("h2", { id: "dialog-title" }, title),
    h("button", { class: "button small", type: "button", onclick: () => dialog.close() }, "Close")), h("div", { class: "dialog-body" }, body));
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
const field = (id, label, control) => { control.id = id; return h("div", { class: "field" }, h("label", { for: id }, label), control); };

function openOverride(packet) {
  const error = h("div", { role: "alert" });
  const narrative = h("textarea", { rows: 6, value: packet.evidence.redacted_narrative || "" });
  const docs = packet.evidence.attachments.map((a) => ({ id: a.attachment_id, before: a.extracted_text_redacted || "", input: h("textarea", { rows: 6, value: a.extracted_text_redacted || "" }), name: a.filename }));
  const save = async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      await api(`/claims/${packet.claim_id}/redaction-override`, { method: "POST", body: {
        redacted_narrative: narrative.value,
        attachments: docs.filter((d) => d.input.value.trim() && d.input.value !== d.before).map((d) => ({ attachment_id: d.id, extracted_text_redacted: d.input.value })),
      } });
      $("dialog").close();
      await Promise.all([loadClaim(), loadQueue()]);
      banner("Corrected text saved. Submit the claim to run the checks.");
    } catch (e) {
      button.disabled = false;
      if (!(e instanceof ApiError)) throw e;
      error.replaceChildren(h("p", { class: "note warning" }, explain(e)));
    }
  };
  openDialog("Redaction override", error, h("p", null, "Remove any names, numbers or addresses that are still visible. Keep the surrogate tokens."),
    field("override-narrative", "Claimant's account", narrative), docs.map((d, i) => field(`override-${i}`, d.name, d.input)),
    h("div", { class: "dialog-foot" }, h("button", { class: "button primary", type: "button", onclick: save }, "Save corrected text")));
}

function openNewClaim() {
  const presets = state.config.presets;
  const error = h("div", { role: "alert" });
  const inputs = {
    claimant_name: h("input", { maxlength: 128 }), policy_id: h("input", { required: true, maxlength: 128 }),
    claim_type: h("select", null, ["HEALTH", "AUTO", "LIFE", "GENERAL"].map((t) => h("option", { value: t }, words(t)))),
    incident_date: h("input", { type: "date", required: true }),
    claimed_amount: h("input", { type: "number", min: "0.01", step: "0.01", required: true }),
    narrative: h("textarea", { required: true, rows: 5, maxlength: 20000 }),
  };
  const file = h("input", { type: "file", accept: ".pdf,.png,.jpg,.jpeg" });
  const sample = h("p", { class: "note" });
  const hint = h("p", { class: "note" });
  let preset = null;
  const read = () => ({ ...Object.fromEntries(Object.entries(inputs).map(([k, el]) => [k, el.value.trim()])) });
  const update = () => {
    const now = read();
    const same = preset && Object.entries(preset.claim).every(([k, v]) => k === "claimed_amount" ? Number(now[k]) === Number(v) : now[k] === v) && !file.files.length;
    sample.hidden = !(preset?.bill && !file.files.length);
    sample.textContent = preset?.bill ? `Attaches the synthetic bill ${preset.bill}. If another claim already uses it, triage flags a duplicate.` : "";
    hint.className = `note ${same ? "" : "warning"}`;
    hint.textContent = same ? "This scenario runs offline from start to finish, including the AI answer if it reaches the AI."
      : "Custom text: redaction, fraud triage and MCP run live. In offline mode there is no recorded AI answer, so the claim goes to a person without one.";
  };
  const pick = h("select", { onchange: () => {
    preset = presets.find((p) => p.id === pick.value) || null;
    for (const [k, el] of Object.entries(inputs)) el.value = preset?.claim[k] ?? (k === "claim_type" ? "HEALTH" : "");
    file.value = "";
    update();
  } }, presets.map((p) => h("option", { value: p.id }, p.title)), h("option", { value: "" }, "Blank claim"));

  const form = h("form", { onsubmit: async (event) => {
    event.preventDefault();
    const button = form.querySelector("[type=submit]");
    button.disabled = true;
    error.replaceChildren();
    try {
      const body = read();
      if (!body.claimant_name) delete body.claimant_name;
      const created = await api("/claims", { method: "POST", body, headers: { "Idempotency-Key": crypto.randomUUID() } });
      let upload = file.files[0];
      if (!upload && preset?.bill) {
        const response = await fetch(`/ui/sample-bills/${encodeURIComponent(preset.bill)}`);
        if (!response.ok) throw new ApiError(response.status, "The sample bill could not be loaded");
        upload = new File([await response.blob()], preset.bill);
      }
      if (upload) {
        const data = new FormData();
        data.append("file", upload);
        await api(`/claims/${created.claim_id}/attachments`, { method: "POST", body: data });
      }
      await api(`/claims/${created.claim_id}/submit`, { method: "POST" });
      $("dialog").close();
      state.filter = "ALL";
      await openClaim(created.claim_id);
    } catch (e) {
      button.disabled = false;
      if (!(e instanceof ApiError)) throw e;
      error.replaceChildren(h("p", { class: "note warning" }, explain(e)));
    }
  }, oninput: update, class: "dialog-body" },
  error,
  h("p", { class: "note" }, "Use made-up details only."),
  presets.length > 0 && field("claim-preset", "Scenario", pick),
  h("div", { class: "grid-2" }, field("claim-name", "Claimant name (always redacted)", inputs.claimant_name), field("claim-policy", "Policy ID", inputs.policy_id),
    field("claim-type", "Claim type", inputs.claim_type), field("claim-date", "Incident date", inputs.incident_date),
    field("claim-amount", "Claimed amount", inputs.claimed_amount), field("claim-file", "Bill (PDF, PNG or JPEG)", file)),
  sample, field("claim-story", "What happened", inputs.narrative), hint,
  h("div", { class: "dialog-foot" }, h("button", { class: "button primary", type: "submit" }, "Submit claim")));
  openDialog("New demo claim", form);
  if (presets.length) pick.dispatchEvent(new Event("change"));
  else update();
}

async function openAudit(path, title) {
  let data;
  try { data = await api(path); } catch (error) { $("dialog").close(); fail(error); return; }
  const traces = data.claims || [data];
  const json = JSON.stringify(data, null, 2);
  const show = (value) => value && typeof value === "object" ? JSON.stringify(value) : String(value);
  const cards = traces.map((trace) => h("section", null, traces.length > 1 && h("h3", { class: "mono" }, trace.claim_id),
    h("ol", { class: "trace" }, trace.steps.map((s) => h("li", { class: `phase-${s.phase}` },
      h("div", null, h("strong", { class: "small-text" }, PHASES[s.phase]), h("p", { class: "small-text muted" }, new Date(s.created_at).toLocaleTimeString())),
      h("div", null, h("strong", null, s.phase === "mcp" ? s.details.tool_name : words(s.event_type)),
        h("dl", null, Object.entries(s.details).filter(([k]) => k !== "tool_name").map(([k, v]) => [h("dt", null, words(k)), h("dd", null, show(v))]),
          h("dt", null, "Request ID"), h("dd", null, h("button", { class: "link mono", type: "button", onclick: () => openAudit(`/audit/replay/${encodeURIComponent(s.request_id)}`, "Replay by request ID") }, s.request_id)))))))));
  const view = h("div", null, cards);
  const raw = h("pre", { class: "document", tabindex: "0" }, json);
  const tab = (label, node, selected) => h("button", { type: "button", role: "tab", "aria-selected": String(selected), onclick: (e) => {
    for (const other of e.currentTarget.parentNode.children) other.setAttribute("aria-selected", String(other === e.currentTarget));
    view.replaceChildren(...[node].flat());
  } }, label);
  const lookup = h("input", { placeholder: "Request ID", "aria-label": "Request ID", required: true });
  openDialog(title,
    h("div", { class: "row between" },
      h("div", { class: "tabs", role: "tablist" }, tab("Timeline", cards, true), tab("Raw JSON", raw, false)),
      h("button", { class: "button small", type: "button", onclick: () => {
        const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
        h("a", { href: url, download: `claimguard-audit-${data.request_id || data.claim_id}.json` }).click();
        URL.revokeObjectURL(url);
      } }, "Download JSON")),
    h("form", { class: "lookup", onsubmit: (e) => { e.preventDefault(); openAudit(`/audit/replay/${encodeURIComponent(lookup.value.trim())}`, "Replay by request ID"); } }, lookup,
      h("button", { class: "button small", type: "submit" }, "Replay this request ID")),
    view);
}

/* ---------- Start ---------- */

async function start() {
  document.addEventListener("pointerover", linkTokens);
  $("new-claim").addEventListener("click", openNewClaim);
  $("key-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const key = $("key-input").value.trim();
    $("key-input").value = "";
    if (key) signIn(key, state.config.roles.find((r) => r.key === key)?.role || null);
  });
  $("queue-toggle").addEventListener("click", () => {
    $("queue-toggle").setAttribute("aria-expanded", String($("queue").classList.toggle("open")));
  });
  state.config = await api("/ui/config");
  const saved = sessionStorage.getItem("role");
  const first = state.config.roles.find((r) => r.role === (saved || "adjuster")) || state.config.roles[0];
  await signIn(first?.key || null, first?.role || null);
  if (state.queue.length && !state.claimId) await openClaim(state.queue[0].claim_id);
  else renderClaim();
  setInterval(async () => {
    if (document.hidden || $("dialog").open) return;
    const wasEmpty = state.queue.length === 0;
    await loadQueue();
    if (wasEmpty && state.queue.length && !state.claimId) openClaim(state.queue[0].claim_id);
  }, 6000);
}
start().catch((error) => banner(error.message, "error"));
