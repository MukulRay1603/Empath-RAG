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
const loadBar = $("load-progress");
const loader = $("loader");
const loaderLabel = $("loader-label");
const composerHome = $("composer-home");
const dock = $("dock");
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const touch = matchMedia("(pointer: coarse)");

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
let failed = false;
let watchdog = 0;
let slowNote = 0;
const REPLY_LIMIT_MS = 30000;
const SLOW_LOAD_MS = 5000;
const pending = new Map();
const plan = []; // { action, sources } per reply, for "Save my plan"
// Messages sent before the engine is ready wait here, then go in order.
const queued = [];

function setLoader(label) {
  if (label) loaderLabel.textContent = label;
}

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
  python: "Loading. The first visit downloads about 64 MB, then your browser keeps a copy.",
  model: "Loading the safety check.",
};

worker.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === "progress" && STAGES[msg.stage]) {
    setStatus(STAGES[msg.stage]);
  } else if (msg.type === "bytes") {
    // Capped below 100 until the engine says it is ready: the total is the
    // build's estimate, and the last step after downloading is starting up.
    if (msg.total > 0) {
      const pct = Math.min(99, Math.floor((100 * msg.loaded) / msg.total));
      loadBar.value = pct;
      setLoader(`Getting ready ${pct}%`);
    }
  } else if (msg.type === "ready") {
    ready = true;
    clearTimeout(slowNote);
    armWatchdog();
    loadBar.hidden = true;
    setLoader("Ready");
    loader.classList.add("is-ready");
    resetBtn.disabled = false;
    for (const q of queued.splice(0)) worker.postMessage(q);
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
    armWatchdog();
    if (!waiting) send.disabled = false;
  } else if (msg.type === "error") {
    const slot = pending.get(msg.id);
    pending.delete(msg.id);
    if (slot) renderFailure(slot);
    waiting -= 1;
    armWatchdog();
    if (!waiting) send.disabled = false;
  } else if (msg.type === "fatal") {
    failApp();
  }
};

// The worker file itself failed to load or start.
worker.onerror = (event) => {
  event.preventDefault();
  if (!ready) failApp();
};

// A reply takes well under a second. If one never comes, say so.
function armWatchdog() {
  clearTimeout(watchdog);
  if (!ready || !waiting || failed) return;
  const armed = Date.now();
  watchdog = setTimeout(() => {
    // The phone slept: the engine was paused too, so give it another turn.
    if (Date.now() - armed > REPLY_LIMIT_MS + 3000) armWatchdog();
    else failApp();
  }, REPLY_LIMIT_MS);
}

function failApp() {
  if (failed) return;
  failed = true;
  ready = false;
  clearTimeout(watchdog);
  clearTimeout(slowNote);
  worker.terminate();
  loadBar.hidden = true;
  loader.classList.add("is-failed");
  setLoader("Could not start");
  queued.length = 0;
  for (const slot of pending.values()) renderOffline(slot);
  pending.clear();
  waiting = 0;
  send.disabled = false;
  resetBtn.disabled = false;
  setStatus("The app isn't working in this browser right now. Reloading the page may help. If you need someone now, call or text 988.", true);
}

// No engine, so the message was not read. Give the ways to reach a person.
function renderOffline(slot) {
  slot.replaceChildren();
  slot.classList.add("is-crisis");
  const body = document.createElement("div");
  body.className = "reply-text";
  body.append(renderMarkdown(
    "I couldn't read your message, because the app isn't working in this browser. These people can help now:\n\n" +
    "- **Call or text [988](tel:988)** if you're thinking about suicide or need to talk (24/7)\n" +
    "- **Call [911](tel:911)** if anyone is in danger\n" +
    "- **UMD Counseling Center: [301-314-7651](tel:3013147651)**. Counselors answer crisis calls 24/7\n\n" +
    "For anything else, [counseling.umd.edu](https://counseling.umd.edu/) is a good place to start.",
  ));
  slot.append(body);
}

// ---- rendering --------------------------------------------------------

function safeHref(url) {
  try {
    const u = new URL(url, location.href);
    if (["https:", "tel:", "sms:", "mailto:"].includes(u.protocol)) return u.href;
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

const PHONE_RE = /\b(?:\d{3}-\d{3}-\d{4}|988|911)\b/g;
const EMAIL_RE = /[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g;

function contactsOf(contact) {
  const text = contact || "";
  return {
    phones: [...new Set(text.match(PHONE_RE) || [])].slice(0, 2),
    emails: [...new Set(text.match(EMAIL_RE) || [])].slice(0, 1),
  };
}

// Registry descriptions written for maintainers, not students, are skipped.
function studentSummary(text) {
  if (!text || /curated corpus|present in the/i.test(text)) return "";
  return text;
}

function actionLink(href, label, ariaLabel) {
  const safe = safeHref(href);
  if (!safe) return null;
  const a = document.createElement("a");
  a.className = "action";
  a.href = safe;
  a.textContent = label;
  if (ariaLabel) a.setAttribute("aria-label", ariaLabel);
  if (safe.startsWith("https:")) {
    a.target = "_blank";
    a.rel = "noopener noreferrer";
  }
  return a;
}

function renderOffices(sources) {
  const list = document.createElement("ul");
  list.className = "offices";
  list.setAttribute("aria-label", "Places that can help");
  for (const s of sources) {
    const href = safeHref(s.url || "");
    if (!href || !s.title) continue;
    const li = document.createElement("li");
    li.className = "office";

    const plate = document.createElement("a");
    plate.className = "sign";
    plate.href = href;
    plate.target = "_blank";
    plate.rel = "noopener noreferrer";
    plate.textContent = s.title;

    const body = document.createElement("div");
    body.className = "office-body";
    const summary = studentSummary(s.text);
    if (summary) {
      const p = document.createElement("p");
      p.className = "office-summary";
      p.textContent = summary;
      body.append(p);
    }
    if (s.hours) {
      const p = document.createElement("p");
      p.className = "office-hours";
      p.textContent = s.hours;
      body.append(p);
    }
    const actions = document.createElement("div");
    actions.className = "office-actions";
    const { phones, emails } = contactsOf(s.contact);
    for (const phone of phones) {
      const a = actionLink(`tel:${phone.replace(/-/g, "")}`, `Call ${phone}`, `Call ${phone}, ${s.title}`);
      if (a) actions.append(a);
    }
    for (const email of emails) {
      const a = actionLink(`mailto:${email}`, "Email", `Email ${s.title}, ${email}`);
      if (a) actions.append(a);
    }
    const site = actionLink(href, "Website", `Website: ${s.title}, ${domainOf(href)}`);
    if (site) actions.append(site);
    body.append(actions);
    if (s.last_verified) {
      const p = document.createElement("p");
      p.className = "office-checked";
      p.textContent = `${domainOf(href)}, details checked ${s.last_verified}`;
      body.append(p);
    }
    li.append(plate, body);
    list.append(li);
  }
  return list.children.length ? list : null;
}

// Put the student's message at the top, so a long reply is read from its
// first line and not from its last.
function showTurn(reply) {
  if (!reply.isConnected) return;
  const top = reply.previousElementSibling || reply;
  top.scrollIntoView({ block: "start", behavior: calm.matches ? "auto" : "smooth" });
}

// Home and conversation are two layouts of one page. The message box is the
// same element in both, so what is typed is never lost, and it glides from one
// place to the other. Not a view transition: those ignore taps while they run,
// and the 988 buttons must always work.
function setLayout(chatting) {
  if (document.body.classList.contains("has-chat") === chatting) return;
  const before = form.getBoundingClientRect().top;
  document.body.classList.toggle("has-chat", chatting);
  document.body.classList.toggle("is-home", !chatting);
  (chatting ? dock : composerHome).append(form);
  window.scrollTo(0, 0);
  if (!touch.matches) input.focus({ preventScroll: true });
  if (calm.matches || !form.animate) return;
  const shift = before - form.getBoundingClientRect().top;
  form.animate([{ transform: `translateY(${shift}px)` }, { transform: "none" }], { duration: 460, easing: "cubic-bezier(0.16, 1, 0.3, 1)" });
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
  const label = document.createElement("span");
  label.className = "visually-hidden";
  label.textContent = "Reading";
  p.append(label);
  for (let i = 0; i < 3; i += 1) {
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.setAttribute("aria-hidden", "true");
    p.append(dot);
  }
  reply.append(p);
  log.append(reply);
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
    // Three offices up front; the rest one tap away, so the reply stays short.
    const sources = result.sources || [];
    const signs = renderOffices(sources.slice(0, 3));
    if (signs) slot.append(signs);
    const extra = renderOffices(sources.slice(3));
    if (extra) {
      const more = document.createElement("details");
      more.className = "more-offices";
      const summary = document.createElement("summary");
      summary.textContent = `More places that can help (${extra.children.length})`;
      more.append(summary, extra);
      slot.append(more);
    }
  }
  plan.push({ action: result.action, sources: showSigns ? result.sources : [] });
  saveBtn.disabled = false;
  showTurn(slot);
}

function renderSlowNote() {
  for (const slot of pending.values()) {
    const p = document.createElement("p");
    p.className = "slow-note";
    inline(p, "Still loading. Your message hasn't been read yet. If you need someone now, call or text [988](tel:988), or call [911](tel:911).");
    slot.append(p);
  }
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
  if (!text) return;
  turnIndex += 1;
  const id = `${sessionId}-${turnIndex}`;
  const slot = addStudentTurn(text);
  pending.set(id, slot);
  if (document.body.classList.contains("has-chat")) showTurn(slot);
  else setLayout(true);
  waiting += 1;
  const audienceMode = form.elements.about.value;
  const msg = { type: "turn", id, text, sessionId, audienceMode, turnIndex };
  if (ready) {
    send.disabled = true;
    worker.postMessage(msg);
    armWatchdog();
  } else if (failed) {
    renderOffline(pending.get(id));
    pending.delete(id);
    waiting -= 1;
  } else {
    queued.push(msg);
    setStatus("Your message will send as soon as the app is ready.");
    // The first visit can take a while on a phone. Nobody in trouble should
    // sit and watch dots.
    if (!slowNote) slowNote = setTimeout(renderSlowNote, SLOW_LOAD_MS);
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  submit(input.value);
  input.value = "";
  // On a phone the keyboard would cover the reply, so let it close.
  if (touch.matches) input.blur();
  else input.focus({ preventScroll: true });
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
});

for (const btn of document.querySelectorAll(".sign--starter")) {
  btn.addEventListener("click", () => {
    // One tap: the sign is the message.
    if (btn.dataset.friend) form.elements.about.value = "helping_friend";
    submit(btn.dataset.text);
  });
}

resetBtn.addEventListener("click", () => {
  if (!failed) worker.postMessage({ type: "reset", sessionId });
  sessionId = newSessionId();
  turnIndex = 0;
  plan.length = 0;
  log.replaceChildren();
  queued.length = 0;
  // A reply still on its way belongs to the old conversation.
  pending.clear();
  form.elements.about.value = "student";
  saveBtn.disabled = true;
  setLayout(false);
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
      const { phones, emails } = contactsOf(s.contact);
      const reach = [...phones, ...emails].join(", ");
      lines.push(`- ${s.title}: ${s.url}${reach ? ` (${reach})` : ""}${s.hours ? `. ${s.hours}` : ""}`);
    }
  }
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "my-support-plan.md";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
