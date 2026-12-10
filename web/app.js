// EmpathRAG v2 page script. All processing happens in worker.mjs, in this
// browser. This file only renders.

const $ = (id) => document.getElementById(id);
const log = $("log");
const form = $("composer");
const input = $("composer-input");
const send = $("send");
const statusEl = $("status");
const saveBtn = $("save");
const resetBtn = $("reset");
const start = $("start");
const loadBar = $("load-progress");

// frame-guard.js marks the page when another site frames it: show the crisis
// strip and a link out, and do not start the engine.
if (document.documentElement.classList.contains("is-framed")) {
  document.getElementById("open-direct").href = location.href;
  throw new Error("framed: engine not started");
}

const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });

let sessionId = newSessionId();
let turnIndex = 0;
let ready = false;
let waiting = 0;
const pending = new Map();
const plan = []; // { action, sources } per reply, for "Save my plan"

function newSessionId() {
  const bytes = new Uint8Array(8);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function setStatus(text, warning = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("is-warning", warning);
}

const STAGES = {
  python: "Loading. The first visit downloads about 63 MB, then your browser keeps a copy.",
  model: "Loading the safety check.",
};

worker.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === "progress" && STAGES[msg.stage]) {
    setStatus(STAGES[msg.stage]);
  } else if (msg.type === "bytes") {
    // Capped below 100 until the engine says it is ready: the total is the
    // build's estimate, and the last step after downloading is starting up.
    if (msg.total > 0) loadBar.value = Math.min(99, Math.floor((100 * msg.loaded) / msg.total));
  } else if (msg.type === "ready") {
    ready = true;
    loadBar.hidden = true;
    input.disabled = false;
    send.disabled = false;
    resetBtn.disabled = false;
    if (msg.semantic) {
      setStatus("");
    } else {
      console.warn("semantic check unavailable:", msg.semanticError);
      setStatus(
        "The extra safety check could not load in this browser. Crisis phrases are still checked; if you are struggling, 988 is always there.",
        true,
      );
    }
  } else if (msg.type === "result") {
    const slot = pending.get(msg.id);
    pending.delete(msg.id);
    if (slot) renderReply(slot, msg.result);
    waiting -= 1;
    if (!waiting) send.disabled = false;
  } else if (msg.type === "error") {
    const slot = pending.get(msg.id);
    pending.delete(msg.id);
    if (slot) renderFailure(slot);
    waiting -= 1;
    if (!waiting) send.disabled = false;
  } else if (msg.type === "fatal") {
    loadBar.hidden = true;
    setStatus("This browser could not start the app. If you need someone now, call or text 988.", true);
  }
};

// ---- rendering --------------------------------------------------------

function safeHref(url) {
  try {
    const u = new URL(url, location.href);
    if (u.protocol === "https:" || u.protocol === "tel:" || u.protocol === "sms:") return u.href;
  } catch {
    /* fall through */
  }
  return null;
}

// Minimal Markdown for the planner's replies: paragraphs, "- " lists,
// **bold** and [text](https:/tel: link). Built with DOM nodes only, never
// innerHTML, so nothing in a reply can become markup.
function inline(parent, text) {
  const re = /\*\*([^*]+)\*\*|\[([^\]]+)\]\(([^)\s]+)\)/g;
  let last = 0;
  let m;
  while ((m = re.exec(text))) {
    if (m.index > last) parent.append(text.slice(last, m.index));
    if (m[1] !== undefined) {
      const strong = document.createElement("strong");
      inline(strong, m[1]);
      parent.append(strong);
    } else {
      const href = safeHref(m[3]);
      if (href) {
        const a = document.createElement("a");
        a.href = href;
        a.textContent = m[2];
        if (href.startsWith("https:")) {
          a.target = "_blank";
          a.rel = "noopener noreferrer";
        }
        parent.append(a);
      } else {
        parent.append(m[2]);
      }
    }
    last = re.lastIndex;
  }
  if (last < text.length) parent.append(text.slice(last));
}

function renderMarkdown(text) {
  const frag = document.createDocumentFragment();
  for (const block of text.split(/\n{2,}/)) {
    const lines = block.split("\n").filter((l) => l.trim());
    if (!lines.length) continue;
    if (lines.every((l) => /^\s*[-*] /.test(l))) {
      const ul = document.createElement("ul");
      for (const l of lines) {
        const li = document.createElement("li");
        inline(li, l.replace(/^\s*[-*] /, ""));
        ul.append(li);
      }
      frag.append(ul);
    } else {
      const p = document.createElement("p");
      lines.forEach((l, i) => {
        if (i) p.append(document.createElement("br"));
        inline(p, l);
      });
      frag.append(p);
    }
  }
  return frag;
}

function domainOf(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
}

function renderSigns(sources) {
  const list = document.createElement("ul");
  list.className = "signs";
  list.setAttribute("aria-label", "Places that can help");
  for (const s of sources) {
    const href = safeHref(s.url || "");
    if (!href || !s.title) continue;
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.className = "sign";
    a.href = href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    const title = document.createElement("span");
    title.className = "sign-title";
    title.textContent = s.title;
    const meta = document.createElement("span");
    meta.className = "sign-meta";
    meta.textContent = s.last_verified ? `${domainOf(href)}, link checked ${s.last_verified}` : domainOf(href);
    a.append(title, meta);
    li.append(a);
    list.append(li);
  }
  return list.children.length ? list : null;
}

function addStudentTurn(text) {
  const li = document.createElement("li");
  li.className = "turn-student";
  li.textContent = text;
  log.append(li);
  const reply = document.createElement("li");
  reply.className = "turn-reply";
  const p = document.createElement("p");
  p.className = "pending";
  p.textContent = "Reading…";
  reply.append(p);
  log.append(reply);
  reply.scrollIntoView({ block: "nearest", behavior: "smooth" });
  return reply;
}

function renderReply(slot, result) {
  slot.replaceChildren();
  slot.classList.add("is-new");
  slot.classList.toggle("is-crisis", result.intercept || result.checkin);
  const body = document.createElement("div");
  body.className = "reply-text";
  body.append(renderMarkdown(result.response));
  slot.append(body);
  // Signs appear in a crisis, or once the conversation reaches the offer
  // stage, so the first replies listen before they list offices. A
  // check-in turn shows none: the direct question and 988 come first.
  const showSigns = result.intercept || (result.stage === "offer" && !result.checkin);
  if (showSigns) {
    const signs = renderSigns(result.sources);
    if (signs) slot.append(signs);
  }
  plan.push({ action: result.action, sources: showSigns ? result.sources : [] });
  saveBtn.disabled = false;
  slot.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function renderFailure(slot) {
  slot.replaceChildren();
  const p = document.createElement("p");
  p.textContent = "Something went wrong reading that message. Please send it again. If you need someone now, call or text 988.";
  slot.append(p);
}

// ---- actions ---------------------------------------------------------

function submit(text) {
  text = text.trim();
  if (!text || !ready) return;
  start.hidden = true;
  document.body.classList.add("has-chat");
  turnIndex += 1;
  const id = `${sessionId}-${turnIndex}`;
  pending.set(id, addStudentTurn(text));
  waiting += 1;
  send.disabled = true;
  const audienceMode = form.elements.about.value;
  worker.postMessage({ type: "turn", id, text, sessionId, audienceMode, turnIndex });
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  submit(input.value);
  input.value = "";
  input.focus();
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
});

for (const btn of document.querySelectorAll(".sign--starter")) {
  btn.addEventListener("click", () => {
    if (btn.dataset.friend) form.elements.about.value = "helping_friend";
    input.value = btn.dataset.text;
    input.focus();
  });
}

resetBtn.addEventListener("click", () => {
  worker.postMessage({ type: "reset", sessionId });
  sessionId = newSessionId();
  turnIndex = 0;
  plan.length = 0;
  log.replaceChildren();
  start.hidden = false;
  document.body.classList.remove("has-chat");
  saveBtn.disabled = true;
  input.focus();
});

// "Save my plan" writes a Markdown file on this device. It holds the
// suggested next steps and places, not the student's messages.
saveBtn.addEventListener("click", () => {
  const seen = new Set();
  const lines = [
    "# My support plan",
    "",
    `Saved ${new Date().toLocaleDateString()} from EmpathRAG (a student research project, not a UMD service).`,
    "",
    "If you are thinking about suicide or are in danger: call or text 988, or call 911.",
    "",
    "## Next steps",
    "",
  ];
  for (const p of plan) if (p.action && !seen.has(p.action)) { seen.add(p.action); lines.push(`- ${p.action}`); }
  lines.push("", "## Places that can help", "");
  for (const p of plan) {
    for (const s of p.sources || []) {
      if (!s.url || seen.has(s.url)) continue;
      seen.add(s.url);
      lines.push(`- ${s.title}: ${s.url}`);
    }
  }
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "my-support-plan.md";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
