#pragma once

// The built-in web monitor served at /monitor. One static document, inline CSS and JS, no
// external assets: every figure it shows is parsed client-side from GET /metrics on the same
// server, which is the page's only data source. The visual language (dark/light tokens, metric
// cards with sparklines, state badges, the KV gauge, draggable cards) follows the llm-monitor
// dashboard this fork's operator runs, with the chat, backend selection and log scraping left
// out: the engine serves its own metrics, so the page reads nothing else.

#include <string_view>

namespace ninfer::serve {

inline constexpr std::string_view kMonitorPageHtml = R"NINFER_MON(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ninfer · Monitor</title>
<style>
:root {
  --bg: #0f1115; --bg2: #161a21; --card: #1a1f28; --card2: #212734;
  --text: #e6e9ef; --muted: #8b94a3; --line: #2a3140;
  --accent: #4f8cff; --accent2: #6bd4a0; --warn: #e0b34a; --err: #e06c60;
  --queued: #6ba8e0;
  --mono: ui-monospace, "SF Mono", "Cascadia Code", Consolas, "Liberation Mono", monospace;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --card-shadow: 0 1px 2px rgba(0, 0, 0, .3), 0 6px 20px rgba(0, 0, 0, .28);
}
[data-theme="light"] {
  --bg: #f2f4f8; --bg2: #e8ebf1; --card: #ffffff; --card2: #f4f6fa;
  --text: #1c2230; --muted: #5c6675; --line: #d6dbe4;
  --accent: #2f6fd8; --accent2: #1d9e6f; --warn: #b08420; --err: #c04a3e;
  --card-shadow: 0 1px 2px rgba(20, 30, 50, .06), 0 6px 20px rgba(20, 30, 50, .10);
}
* { box-sizing: border-box; }
/* The page shows and hides elements with the hidden attribute. The user agent's `[hidden]`
   rule is weaker than the display rules this sheet sets on the same elements, so the hidden
   ones would stay on screen; this rule keeps the attribute authoritative. */
[hidden] { display: none !important; }
html, body { height: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.55 var(--sans);
  -webkit-font-smoothing: antialiased;
  display: flex; flex-direction: column;
}
.muted { color: var(--muted); } .small { font-size: 12px; }
.hdr { display: flex; align-items: center; gap: 10px; padding: 10px 16px; border-bottom: 1px solid var(--line); background: var(--bg2); }
.hdr__brand { font-weight: 700; letter-spacing: .3px; margin-right: 8px; }
.hdr__spacer { flex: 1; }
.btn { border: 1px solid var(--line); background: var(--card2); color: var(--text); border-radius: 8px; padding: 7px 14px; font: inherit; cursor: pointer; }
.btn--secondary { background: var(--card2); }
.btn--sm { padding: 5px 12px; font-size: 12.5px; font-weight: 600; border-radius: 999px; }
.pill { display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 999px; background: var(--card2); border: 1px solid var(--line); font-size: 12.5px; }
.pill__dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
.pill[data-state="idle"] .pill__dot { background: var(--accent2); }
.pill[data-state="generating"] .pill__dot { background: var(--accent); }
.pill[data-state="queued"] .pill__dot { background: var(--queued); }
.pill[data-state="error"] .pill__dot { background: var(--err); }
.monitor { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 14px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; box-shadow: var(--card-shadow); }
.card__head { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
.card__title { font-weight: 700; }
.badges { display: flex; gap: 6px; margin-left: auto; }
.badge { padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: var(--card2); color: var(--muted); opacity: .45; }
.badge.is-on { opacity: 1; }
.badge[data-s="idle"].is-on { background: color-mix(in srgb, var(--accent2) 22%, var(--card2)); color: var(--accent2); }
.badge[data-s="generating"].is-on { background: color-mix(in srgb, var(--accent) 22%, var(--card2)); color: var(--accent); }
.badge[data-s="queued"].is-on { background: color-mix(in srgb, var(--queued) 22%, var(--card2)); color: var(--queued); }
.badge[data-s="error"].is-on { background: color-mix(in srgb, var(--err) 22%, var(--card2)); color: var(--err); }
.state-card__row { display: flex; gap: 12px; margin-bottom: 10px; min-height: 20px; }
.progress { height: 8px; border-radius: 4px; background: var(--card2); overflow: hidden; }
.progress[data-tone="warn"] .progress__bar { background: var(--warn); }
.progress__bar { height: 100%; border-radius: 4px; background: var(--accent); transition: width .4s; }
.metrics-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 8px; }
.metrics-toolbar__hint { color: var(--muted); font-size: 12px; }
.metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.metric { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; box-shadow: var(--card-shadow); cursor: grab; }
.metric:active { cursor: grabbing; }
.metric--dragging { opacity: 0.45; border-style: dashed; border-color: var(--accent); }
.metric__label { display: flex; align-items: center; gap: 6px; color: var(--muted); font-size: 13px; font-weight: 500; }
.metric__label > span:first-child { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.metric__data { display: contents; }
.metric__value { font-family: var(--sans); font-size: 32px; font-weight: 900; line-height: 1; letter-spacing: -0.3px; font-variant-numeric: tabular-nums; }
.metric__value small { font-size: 12px; font-weight: 500; color: var(--muted); margin-left: 4px; }
.metric__sub { color: var(--muted); font-size: 12px; min-height: 1em; }
.metric canvas { display: block; width: 100%; height: 46px; margin-top: 0; }
.dual { display: flex; justify-content: space-between; gap: 24px; }
.dual__col { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.dual__col:last-child { text-align: right; }
.dual__caption { color: var(--muted); font-size: 12px; min-height: 1em; }
.monitor-row { display: grid; grid-template-columns: minmax(260px, 1fr) minmax(0, 2.4fr); gap: 14px; align-items: stretch; }
.ctx-gauge { position: relative; width: 150px; height: 150px; margin: 6px auto 10px; }
.gauge { width: 150px; height: 150px; }
.gauge__track { stroke: var(--card2); }
.gauge__fill { stroke: var(--accent); transition: stroke-dasharray .4s; }
.ctx-gauge__label { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; }
.ctx-gauge__pct { font-size: 28px; font-weight: 900; font-family: var(--sans); font-variant-numeric: tabular-nums; }
.facts { display: grid; grid-template-columns: minmax(140px, max-content) 1fr; gap: 10px 24px; margin: 8px 0 0; }
.facts dt { color: var(--muted); }
.facts dd { margin: 0; font-variant-numeric: tabular-nums; }
.source-note { color: var(--muted); font-size: 12px; text-align: center; }
.key-overlay { position: fixed; inset: 0; background: rgba(0, 0, 0, .55); display: flex; align-items: center; justify-content: center; z-index: 10; }
/* ---------------- tabs ---------------- */
.tabs { display: flex; gap: 4px; background: var(--card2); border: 1px solid var(--line); border-radius: 999px; padding: 3px; }
.tab { border: 0; background: transparent; color: var(--muted); font: inherit; font-size: 12.5px; font-weight: 600; padding: 5px 14px; border-radius: 999px; cursor: pointer; }
.tab[data-active="1"] { background: var(--accent); color: #fff; }
/* ---------------- chat tab ---------------- */
.chat { flex: 1; display: flex; flex-direction: column; min-height: 0; }
.chat__bar { display: flex; align-items: center; gap: 8px; padding: 8px 16px 10px; border-top: 1px solid var(--line); background: var(--bg2); }
.chat__params { margin: 12px 16px 0; }
.chat__params-grid { display: flex; flex-wrap: wrap; gap: 10px 18px; }
.chat__params-grid label { display: flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--muted); }
.chat__params-grid input, .chat__params-grid select { background: var(--card2); border: 1px solid var(--line); color: var(--text); border-radius: 6px; padding: 4px 8px; font: inherit; font-size: 12.5px; width: 88px; }
.chat__scroll { flex: 1; overflow-y: auto; padding: 16px; }
.chat__empty { margin: 18vh auto 0; text-align: center; display: flex; flex-direction: column; gap: 6px; max-width: 420px; }
.chat__empty-title { font-weight: 700; font-size: 16px; }
#chat-msgs { display: flex; flex-direction: column; gap: 14px; }
.msg { display: flex; flex-direction: column; max-width: 82%; }
.msg--user { align-self: flex-end; align-items: flex-end; }
.msg--assistant { align-self: flex-start; align-items: flex-start; }
.msg .bubble { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 9px 13px; box-shadow: var(--card-shadow); overflow-wrap: anywhere; }
.msg--user .bubble { background: var(--accent); border-color: var(--accent); color: #fff; }
.msg__meta { display: flex; align-items: center; gap: 8px; margin-top: 4px; font-size: 11.5px; color: var(--muted); }
.msg__meta .btn { padding: 2px 8px; font-size: 11px; }
.msg details.think { margin-bottom: 6px; border: 1px dashed var(--line); border-radius: 8px; padding: 4px 10px; max-width: 100%; }
.msg details.think summary { cursor: pointer; color: var(--muted); font-size: 12px; }
.msg details.think .thinking { color: var(--muted); font-size: 12.5px; white-space: pre-wrap; margin-top: 6px; max-height: 260px; overflow-y: auto; }
.bubble pre { background: var(--bg2); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; overflow-x: auto; margin: 6px 0; }
.bubble code { font-family: var(--mono); font-size: 12.5px; background: var(--bg2); border-radius: 4px; padding: 1px 4px; }
.bubble pre code { background: none; padding: 0; }
.bubble table { border-collapse: collapse; margin: 6px 0; }
.bubble th, .bubble td { border: 1px solid var(--line); padding: 3px 8px; font-size: 12.5px; }
.typing i { display: inline-block; width: 5px; height: 5px; margin-right: 3px; border-radius: 50%; background: var(--muted); animation: blink 1s infinite; }
.typing i:nth-child(2) { animation-delay: .2s; }
.typing i:nth-child(3) { animation-delay: .4s; }
@keyframes blink { 0%, 80%, 100% { opacity: .2; } 40% { opacity: 1; } }
.chat__composer { display: flex; gap: 10px; align-items: flex-end; padding: 12px 16px; border-top: 1px solid var(--line); background: var(--bg2); }
.chat__composer textarea { flex: 1; resize: vertical; min-height: 44px; max-height: 180px; background: var(--card); border: 1px solid var(--line); color: var(--text); border-radius: 10px; padding: 9px 12px; font: inherit; }
.chat__composer textarea:focus { outline: none; border-color: var(--accent); }
.chat__composer-side { display: flex; flex-direction: column; gap: 6px; }
.key-card { width: min(420px, calc(100vw - 32px)); text-align: center; }
.key-card__icon { font-size: 26px; line-height: 1; }
.key-card__title { font-weight: 700; font-size: 17px; margin: 8px 0 6px; }
.key-card input { width: 100%; margin: 10px 0; background: var(--card2); color: var(--text); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font: inherit; }
.key-field { position: relative; }
.key-field input { padding-right: 40px; }
.key-field__eye {
  position: absolute; right: 4px; top: 50%; transform: translateY(-50%);
  display: flex; align-items: center; justify-content: center;
  width: 32px; height: 32px; padding: 0; cursor: pointer;
  background: none; border: 0; border-radius: 8px; color: var(--muted);
}
.key-field__eye:hover { color: var(--text); background: var(--card); }
.key-field__eye svg { width: 18px; height: 18px; }
/* The crossed eye marks the masked state; the plain eye marks the key as readable. */
.key-field__eye .slash { opacity: 1; transition: opacity .15s; }
.key-field__eye[data-state="shown"] .slash { opacity: 0; }
.key-card__row { display: flex; gap: 8px; justify-content: center; }
.key-card__msg { min-height: 1.2em; margin: 8px 0 0; }
@media (max-width: 1000px) { .metrics { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 760px) { .monitor-row { grid-template-columns: 1fr; } }
@media (max-width: 560px) { .metrics { grid-template-columns: 1fr; } }
.card__spacer { margin-left: auto; }
/* The requests numbers live under the KV cache gauge now (the Requests card is gone) */
.strip { margin-top: 4px; padding-top: 8px; border-top: 1px dashed var(--line); font-size: 12.5px; color: var(--muted); text-align: center; }
.strip b { color: var(--text); font-weight: 600; }
.kv-strip { display: flex; justify-content: center; gap: 30px; margin-top: 2px; }
.kv-stat { text-align: center; min-width: 64px; }
.kv-stat__n { display: block; font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.15; }
.kv-stat__l { display: block; color: var(--muted); font-size: 12px; }
#run-now.hot { color: var(--accent); }
#wait-now.hot { color: var(--warn); }
/* Recent requests table (server-driven columns, like the reference dashboard) */
.table-wrap { overflow-x: auto; }
.req-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.req-table th { text-align: left; color: var(--muted); font-weight: 600; padding: 6px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.req-table td { padding: 6px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; font-family: var(--mono); }
.req-table tr:last-child td { border-bottom: none; }
.req-table .num { text-align: right; }
.chip { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: var(--card2); }
/* Model log console */
.log-view { background: var(--bg); border: 1px solid var(--line); border-radius: 8px; font-family: var(--mono); font-size: 12px; line-height: 1.5; padding: 8px 10px; height: 260px; overflow-y: auto; white-space: pre-wrap; word-break: break-word; }
.log-line--warn { color: var(--warn); }
.log-line--err { color: var(--err); }
.log-empty { color: var(--muted); }
</style>
</head>
<body>
<header class="hdr">
  <span class="hdr__brand">Ninfer · Monitor</span>
  <nav class="tabs" id="tabs" aria-label="views">
    <button type="button" class="tab" data-tab="monitor">Monitor</button>
    <button type="button" class="tab" data-tab="chat">Chat</button>
  </nav>
  <span class="hdr__spacer"></span>
  <span class="pill" id="state-pill" data-state="idle"><span class="pill__dot"></span><span id="state-text">connecting</span></span>
  <button type="button" class="btn btn--secondary btn--sm" id="key-btn" hidden>API key</button>
  <button type="button" class="btn btn--secondary btn--sm" id="theme-btn" title="Toggle theme">Theme</button>
</header>
<main class="monitor" id="view-monitor">
  <div class="card state-card">
    <div class="card__head">
      <span class="card__title">Model state</span>
      <span class="badges" id="state-badges">
        <span class="badge" data-s="idle">Idle</span>
        <span class="badge" data-s="generating">Generating</span>
        <span class="badge" data-s="queued">Queued</span>
        <span class="badge" data-s="error">Error</span>
      </span>
    </div>
    <div class="state-card__row"><span id="state-label">Connecting to /metrics…</span><span class="muted" id="state-detail"></span></div>
    <div class="progress" id="state-progress"><div class="progress__bar" id="state-bar" style="width:0%"></div></div>
  </div>

  <div class="metrics-toolbar">
    <span class="metrics-toolbar__hint">Drag cards to rearrange (remembered in this browser)</span>
    <button type="button" class="btn btn--secondary btn--sm" id="metric-reset" hidden>Reset order</button>
  </div>
  <div class="metrics" id="metrics"></div>

  <div class="monitor-row">
    <div class="card ctx-card">
      <span class="card__title">KV cache</span>
      <div class="ctx-gauge">
        <svg class="gauge" viewBox="0 0 120 120">
          <circle class="gauge__track" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="314.2 314.2" transform="rotate(-90 60 60)"/>
          <circle class="gauge__fill" id="kv-fill" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="0 314.2" transform="rotate(-90 60 60)"/>
        </svg>
        <div class="ctx-gauge__label"><span class="ctx-gauge__pct" id="kv-pct">–</span><span class="muted small" id="kv-sub"></span></div>
      </div>
      <div class="kv-strip">
        <div class="kv-stat"><span class="kv-stat__n" id="run-now">–</span><span class="kv-stat__l">Running</span></div>
        <div class="kv-stat"><span class="kv-stat__n" id="wait-now">–</span><span class="kv-stat__l">Waiting</span></div>
      </div>
      <div class="strip" id="req-strip"></div>
    </div>
    <div class="card">
      <div class="card__head"><span class="card__title">Recent requests</span><span class="card__spacer"></span><span class="pill" id="req-totals">waiting…</span></div>
      <div class="table-wrap"><table class="req-table"><thead id="req-head"></thead><tbody id="req-body"><tr><td class="muted">waiting for data…</td></tr></tbody></table></div>
    </div>
  </div>

  <div class="card" id="log-card">
    <div class="card__head"><span class="card__title">Model log</span><span class="card__spacer"></span><span class="muted small" id="log-source"></span><button class="btn btn--sm" id="log-pause" type="button">Pause</button></div>
    <div class="log-view" id="log-view"><div class="log-empty">waiting for data…</div></div>
  </div>

  <div class="card" id="engine-facts">
    <div class="card__head"><span class="card__title">Engine facts</span><span class="muted small" id="facts-sum"></span></div>
    <dl class="facts" id="facts"></dl>
  </div>

  <p class="source-note" id="source-note">data source: GET /metrics · polling every 2 s</p>
</main>

<section class="chat" id="view-chat" hidden>
  <div class="chat__scroll" id="chat-scroll">
    <div class="chat__empty" id="chat-empty">
      <div class="chat__empty-title">Chat with <span id="chat-empty-model">this server</span></div>
      <div class="muted small">Streaming completions from the same engine the monitor watches. History stays in this browser.</div>
    </div>
    <div id="chat-msgs"></div>
  </div>
  <div class="card chat__params" id="chat-params" hidden>
    <div class="chat__params-grid">
      <label>temperature <input type="number" id="cp-temp" step="0.1" min="0" max="2" value="1"></label>
      <label>top_p <input type="number" id="cp-top-p" step="0.05" min="0" max="1" value="0.95"></label>
      <label>top_k <input type="number" id="cp-top-k" step="1" min="0" value="20"></label>
      <label>max_tokens <input type="number" id="cp-max" step="256" min="1" placeholder="engine default"></label>
      <label>seed <input type="number" id="cp-seed" step="1" placeholder="random"></label>
      <label>thinking
        <select id="cp-thinking">
          <option value="">off</option><option value="low">low</option>
          <option value="medium">medium</option><option value="high">high</option>
        </select>
      </label>
    </div>
    <p class="muted small" style="margin:8px 0 0">Parameters persist in this browser only. NInfer accepts reasoning_effort low/medium; unsupported values are retried without them.</p>
  </div>
  <form class="chat__composer" id="chat-composer">
    <textarea id="chat-input" rows="2" placeholder="Send a message… (Enter to send, Shift+Enter for newline)"></textarea>
    <div class="chat__composer-side">
      <button type="button" class="btn btn--sm" id="chat-stop-btn" hidden>Stop</button>
      <button type="submit" class="btn btn--sm" id="chat-send-btn" style="background:var(--accent);border-color:var(--accent);color:#fff">Send</button>
    </div>
  </form>
  <div class="chat__bar">
    <span class="pill"><span class="pill__dot" style="background:var(--accent2)"></span><span id="chat-model">loading model…</span></span>
    <span class="hdr__spacer"></span>
    <button type="button" class="btn btn--secondary btn--sm" id="chat-params-btn" title="Sampling parameters">Params</button>
    <button type="button" class="btn btn--secondary btn--sm" id="chat-export-btn" title="Export chat as Markdown">Export</button>
    <button type="button" class="btn btn--secondary btn--sm" id="chat-new-btn" title="Start a new chat">New chat</button>
  </div>
</section>

<div class="key-overlay" id="key-overlay" hidden>
  <div class="card key-card">
    <div class="key-card__icon">🔒</div>
    <div class="key-card__title">API key</div>
    <p class="muted small">This server protects <code>GET /metrics</code> with an API key. Enter it to open the
      monitor: the key is kept in this browser's local storage and sent as an
      <code>Authorization: Bearer</code> token.</p>
    <div class="key-field">
      <input type="password" id="key-input" placeholder="API key" autocomplete="off">
      <button type="button" class="key-field__eye" id="key-eye" data-state="hidden"
              title="Show the API key" aria-label="Show the API key" aria-pressed="false">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12z"></path>
          <circle cx="12" cy="12" r="2.7"></circle>
          <line class="slash" x1="4" y1="20" x2="20" y2="4"></line>
        </svg>
      </button>
    </div>
    <div class="key-card__row">
      <button type="button" class="btn btn--secondary btn--sm" id="key-clear">Remove saved key</button>
      <button type="button" class="btn btn--sm" id="key-save" style="background:var(--accent);border-color:var(--accent);color:#fff">Unlock</button>
    </div>
    <p class="muted small key-card__msg" id="key-msg"></p>
  </div>
</div>

<script>
"use strict";
const $ = (id) => document.getElementById(id);
const POLL_MS = 2000;
const SERIES_CAP = 60;
const ORDER_KEY = "ninfer-monitor-card-order";
const THEME_KEY = "ninfer-monitor-theme";
const KEY_STORAGE = "ninfer-monitor-api-key";
const PAGE_VERSION = "0.2";
let serverVersion = "";
let logSeq = 0;
let logPaused = false;

/* ---------------- formatting ---------------- */
function fmtNum(v, digits) {
  if (v == null || !isFinite(v)) return "–";
  return Number(v).toLocaleString(undefined, {
    minimumFractionDigits: 0, maximumFractionDigits: digits == null ? 1 : digits });
}
function fmtBytesGiB(b) { return b == null ? "–" : (b / 1073741824).toFixed(2); }
function fmtDuration(s) {
  if (s == null) return "–";
  s = Math.floor(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h ? h + "h " : "") + (m || h ? m + "m " : "") + sec + "s";
}
function cssColor(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#4f8cff";
}

/* ---------------- sparkline (canvas, from the reference dashboard) ---------------- */
function sparkline(canvas, data, color, overlay) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
  if (!w || !h) return;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d");
  if (!overlay) ctx.clearRect(0, 0, w, h);
  const pts = data.filter((v) => v != null);
  if (!pts.length) return;
  const top = Math.max(...pts, 1);
  const pad = 2 * dpr;
  const x = (i) => pad + (i / (data.length - 1)) * (w - 2 * pad);
  const y = (v) => h - pad - (v / top) * (h - 2 * pad);
  ctx.beginPath();
  if (pts.length === 1) {
    ctx.moveTo(pad, y(pts[0])); ctx.lineTo(w - pad, y(pts[0]));
    ctx.strokeStyle = color; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
    ctx.lineTo(w - pad, h - pad); ctx.lineTo(pad, h - pad); ctx.closePath();
    ctx.globalAlpha = 0.15; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = 1;
    return;
  }
  let started = false;
  data.forEach((v, i) => {
    if (v == null) return;
    if (!started) { ctx.moveTo(x(i), y(v)); started = true; }
    else ctx.lineTo(x(i), y(v));
  });
  ctx.strokeStyle = color; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
  ctx.lineTo(x(data.length - 1), h - pad); ctx.lineTo(x(0), h - pad); ctx.closePath();
  ctx.globalAlpha = 0.15; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = 1;
}

/* ---------------- Prometheus text parsing ---------------- */
// values: Map "name" | "name{label=value,...}" -> number
function parseMetrics(text) {
  const values = new Map();
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const m = line.match(/^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{([^}]*)\})?\s+([-+0-9.eE]+)/);
    if (!m) continue;
    const name = m[1];
    let key = name;
    if (m[3]) {
      const parts = [];
      for (const pair of m[3].split(",")) {
        const kv = pair.match(/^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"([^"]*)"\s*$/);
        if (kv) parts.push(kv[1] + '="' + kv[2] + '"');
      }
      if (parts.length) key = name + "{" + parts.join(",") + "}";
    }
    const v = parseFloat(m[4]);
    if (isFinite(v)) values.set(key, v);
  }
  return values;
}

/* ---------------- state ---------------- */
let apiKey = localStorage.getItem(KEY_STORAGE) || "";
let prev = null;                 // { t: ms, values: Map }
let lastCacheHit = null;         // ratios of the last completed request
let lastMtp = null;
const hist = new Map();          // series id -> number[]
let cardOrder = [];
try { cardOrder = JSON.parse(localStorage.getItem(ORDER_KEY) || "[]"); } catch (e) { cardOrder = []; }
let dragLabel = null;
let lastError = null;

function pushHist(id, v) {
  let a = hist.get(id);
  if (!a) { a = []; hist.set(id, a); }
  a.push(v);
  if (a.length > SERIES_CAP) a.shift();
}
function seriesOf(id) { return hist.get(id) || []; }

// Counter growth between polls; null before the first sample or after a counter reset.
function growth(key, values) {
  if (!prev) return null;
  const now = values.get(key);
  const was = prev.values.get(key);
  if (now == null || was == null) return null;
  const d = now - was;
  return d < 0 ? null : d;
}
function gauge(values, name) {
  for (const [k, v] of values) {
    if (k === name || k.startsWith(name + "{")) return v;
  }
  return null;
}
function gaugeByDevice(values, name) {
  const out = [];
  for (const [k, v] of values) {
    if (!k.startsWith(name + "{")) continue;
    const m = k.match(/device="([^"]+)"/);
    if (m) out.push({ device: m[1], value: v });
  }
  out.sort((a, b) => Number(a.device) - Number(b.device));
  return out;
}

/* ---------------- derived view data ---------------- */
// The NInfer frame of the llm-monitor dashboard, reading nothing but this server's /metrics:
//   - Speed = Δtokens_predicted_total / Δtokens_predicted_seconds_total and
//             Δprompt_tokens_total / Δprompt_seconds_total, the engine's own execution-time
//             counters. A wall-clock difference dilutes a short burst over the poll window
//             (0.3 s of decode in a 2 s window reads as a sixth of the real rate), while the
//             engine's compute seconds restore the rate the request actually ran at.
//   - Cache hit = Δprefix_cache_hit_tokens / (Δprompt_tokens + Δprefix_cache_hit); the prompt
//     counter excludes the reused prefix, so the two add up to the tokens of the request.
//   - Draft accept = Δdraft_accepted_tokens / Δdraft_tokens.
// The two ratios move only when a request completed (Δrequests_total > 0), so they keep the
// meaning "of the work that finished".
function derive(values) {
  const d = {};
  const dt = prev ? (Date.now() - prev.t) / 1000 : 0;
  const window_ok = !!prev && dt > 0.2 && dt <= 10;
  const dPrompt = growth("llamacpp:prompt_tokens_total", values);
  const dPromptSec = growth("llamacpp:prompt_seconds_total", values);
  const dGen = growth("llamacpp:tokens_predicted_total", values);
  const dGenSec = growth("llamacpp:tokens_predicted_seconds_total", values);
  const dReqs = growth("ninfer:requests_total", values);
  const dCache = growth("ninfer:prefix_cache_hit_tokens_total", values);
  const dDraft = growth("ninfer:draft_tokens_total", values);
  const dAcc = growth("ninfer:draft_accepted_tokens_total", values);
  // A window longer than ten seconds is a gap (a reload, a suspended browser): the counters
  // still hold, but averaging them across the gap would paint a rate that never happened.
  d.decodeNow = null;
  d.prefillNow = null;
  if (window_ok) {
    d.decodeNow = dGenSec > 0 ? dGen / dGenSec : 0;
    d.prefillNow = dPromptSec > 0 ? dPrompt / dPromptSec : 0;
  } else if (prev && dt > 10) {
    d.decodeNow = 0;
    d.prefillNow = 0;
  }
  d.decodeAvg = gauge(values, "llamacpp:predicted_tokens_seconds");
  d.prefillAvg = gauge(values, "llamacpp:prompt_tokens_seconds");
  d.kvRatio = gauge(values, "llamacpp:kv_cache_usage_ratio");
  d.kvTokens = gauge(values, "llamacpp:kv_cache_tokens");
  d.processing = gauge(values, "llamacpp:requests_processing");
  d.deferred = gauge(values, "llamacpp:requests_deferred");
  d.parked = gauge(values, "ninfer:parked_requests");
  // A parked request waits for a context slot, a deferred one for admission: both are waiting.
  d.waiting = (d.deferred || 0) + (d.parked || 0);
  d.busySlots = gauge(values, "llamacpp:n_busy_slots_per_decode");
  d.admitted = gauge(values, "ninfer:requests_admitted");
  d.reqTotal = gauge(values, "ninfer:requests_total");
  d.reqFailed = gauge(values, "ninfer:requests_failed_total");
  d.reqRejected = gauge(values, "ninfer:requests_rejected_total");
  d.reqCancelled = gauge(values, "ninfer:waiting_cancelled_requests_total");
  d.reqExpired = gauge(values, "ninfer:waiting_expired_requests_total");
  d.reqRate = null;
  if (prev && dt > 0 && dReqs != null) d.reqRate = dReqs / dt;
  d.uptime = gauge(values, "ninfer:uptime_seconds");
  const prompt = gauge(values, "llamacpp:prompt_tokens_total");
  d.promptCum = prompt;
  // ninfer:reused_prompt_tokens_total repeats ninfer:prefix_cache_hit_tokens_total, so the page
  // reads the hit counter once and never shows the same number twice.
  d.cacheHitTokens = gauge(values, "ninfer:prefix_cache_hit_tokens_total");
  // A ratio describes work that finished, so it moves only when a request completed; between
  // requests the page keeps the last measured ratio instead of blanking the card.
  d.cacheHit = lastCacheHit;
  if (window_ok && dReqs > 0 && (dPrompt + dCache) > 0) {
    lastCacheHit = (100 * dCache) / (dPrompt + dCache);
    d.cacheHit = lastCacheHit;
  }
  const draft = gauge(values, "ninfer:draft_tokens_total");
  const draftAcc = gauge(values, "ninfer:draft_accepted_tokens_total");
  d.hasDraft = draft != null && draft > 0;
  d.mtp = d.hasDraft ? lastMtp : null;
  if (window_ok && dReqs > 0 && dDraft > 0) {
    lastMtp = (100 * dAcc) / dDraft;
    d.mtp = lastMtp;
  }
  d.draftAcc = draftAcc; d.draft = draft;
  d.devices = gaugeByDevice(values, "ninfer:gpu_utilization_percent").map((x) => x.device);
  d.gpu = {};
  for (const fam of ["utilization_percent", "memory_utilization_percent", "memory_used_bytes",
                     "memory_total_bytes", "temperature_celsius", "power_watts",
                     "power_limit_watts", "sm_clock_mhz", "memory_clock_mhz"]) {
    d.gpu[fam] = {};
    for (const x of gaugeByDevice(values, "ninfer:gpu_" + fam)) d.gpu[fam][x.device] = x.value;
  }
  d.hostMemTotal = gauge(values, "ninfer:host_memory_total_bytes");
  d.hostMemUsed = gauge(values, "ninfer:host_memory_used_bytes");
  d.cpu = gauge(values, "ninfer:cpu_utilization_percent");
  return d;
}

/* ---------------- cards ---------------- */
function buildCards(d) {
  const cards = [];
  cards.push({ label: "Speed", unit: "t/s", color: "--accent", color2: "--warn",
    dual: [
      { v: fmtNum(d.decodeNow, 1), caption: "Decode now", unit: "t/s" },
      { v: fmtNum(d.prefillNow, 0), caption: "Prefill now", unit: "t/s" },
    ],
    series: seriesOf("speed-decode"), series2: seriesOf("speed-prefill") });
  if (d.hasDraft) {
    cards.push({ label: "Draft/MTP accept", unit: "%", color: "--accent2",
      value: fmtNum(d.mtp, 1),
      sub: fmtNum(d.draftAcc, 0) + " / " + fmtNum(d.draft, 0) + " tokens",
      series: seriesOf("mtp") });
  }
  cards.push({ label: "Cache hit", unit: "%", color: "--accent2",
    value: fmtNum(d.cacheHit, 1),
    sub: d.cacheHitTokens != null ? fmtNum(d.cacheHitTokens, 0) + " hit · " + fmtNum(d.promptCum, 0) + " fresh" : "",
    series: seriesOf("cache-hit") });
  const devs = d.devices.slice(0, 2);
  if (devs.length) {
    cards.push({ label: "GPU load", unit: "%", color: "--accent2", color2: "--warn",
      dual: devs.map((x) => ({ v: fmtNum(d.gpu.utilization_percent[x], 0), caption: "GPU " + x, unit: "%" })),
      series: seriesOf("gpu-util-" + devs[0]), series2: devs[1] ? seriesOf("gpu-util-" + devs[1]) : null });
    cards.push({ label: "VRAM", unit: "GB", color: "--accent", color2: "--warn",
      dual: devs.map((x) => ({ v: fmtBytesGiB(d.gpu.memory_used_bytes[x]),
        caption: "GPU " + x + " · /" + fmtBytesGiB(d.gpu.memory_total_bytes[x]), unit: "GB" })),
      series: seriesOf("vram-" + devs[0]), series2: devs[1] ? seriesOf("vram-" + devs[1]) : null });
    cards.push({ label: "GPU temp", unit: "°C", color: "--warn", color2: "--accent",
      dual: devs.map((x) => ({ v: fmtNum(d.gpu.temperature_celsius[x], 0),
        caption: "GPU " + x + " · " + fmtNum(d.gpu.power_watts[x], 0) + "W", unit: "°C" })),
      series: seriesOf("temp-" + devs[0]), series2: devs[1] ? seriesOf("temp-" + devs[1]) : null });
  }
  cards.push({ label: "System RAM", unit: "GB", color: "--accent",
    value: d.hostMemUsed != null && d.hostMemTotal != null
      ? fmtBytesGiB(d.hostMemUsed) + " / " + fmtBytesGiB(d.hostMemTotal) : "–",
    sub: d.hostMemUsed != null && d.hostMemTotal != null
      ? fmtNum((d.hostMemUsed / d.hostMemTotal) * 100, 0) + "% used" : "",
    series: seriesOf("host-ram") });
  cards.push({ label: "CPU", unit: "%", color: "--accent2",
    value: fmtNum(d.cpu, 0),
    sub: "whole machine",
    series: seriesOf("cpu") });
  // The Requests card is gone: its numbers (done/failed/rejected + rate) now live under the
  // KV cache gauge as #req-strip, and the per-request detail lives in the Recent requests card.
  if (cardOrder.length) {
    cards.sort((a, b) => {
      const ia = cardOrder.indexOf(a.label), ib = cardOrder.indexOf(b.label);
      return (ia < 0 ? cards.length : ia) - (ib < 0 ? cards.length : ib);
    });
  }
  return cards;
}

function renderCards(cards) {
  const grid = $("metrics");
  if (!grid._cards) grid._cards = new Map();
  const seen = new Set();
  for (const c of cards) {
    seen.add(c.label);
    let el = grid._cards.get(c.label);
    if (!el) {
      el = document.createElement("div");
      el.className = "metric";
      el.draggable = true;
      el.innerHTML = '<div class="metric__label"><span></span></div>' +
        '<div class="metric__data"></div><canvas></canvas>';
      el.querySelector(".metric__label > span").textContent = c.label;
      el.addEventListener("dragstart", () => { dragLabel = c.label; el.classList.add("metric--dragging"); });
      el.addEventListener("dragend", () => { dragLabel = null; el.classList.remove("metric--dragging"); });
      el.addEventListener("dragover", (ev) => ev.preventDefault());
      el.addEventListener("drop", (ev) => {
        ev.preventDefault();
        if (!dragLabel || dragLabel === c.label) return;
        const labels = [...grid.children].map((ch) => ch.dataset.label);
        labels.splice(labels.indexOf(c.label), 1);
        labels.splice(labels.indexOf(dragLabel), 0, dragLabel);
        cardOrder = labels;
        localStorage.setItem(ORDER_KEY, JSON.stringify(cardOrder));
        $("metric-reset").hidden = false;
        renderOnce();
      });
      grid._cards.set(c.label, el);
    }
    el.dataset.label = c.label;
    const dataEl = el.querySelector(".metric__data");
    let dataHtml;
    if (c.dual) {
      dataHtml = '<div class="dual">' + c.dual.map((x) =>
        '<div class="dual__col"><span class="metric__value">' + x.v +
        (x.unit ? "<small>" + x.unit + "</small>" : "") +
        '</span><span class="dual__caption">' + x.caption + "</span></div>").join("") + "</div>";
    } else {
      dataHtml = '<div class="metric__value">' + (c.value == null ? "–" : c.value) +
        (c.unit ? "<small>" + c.unit + "</small>" : "") + "</div>" +
        '<span class="metric__sub">' + (c.sub || "") + "</span>";
    }
    if (dataEl.dataset.h !== dataHtml) { dataEl.innerHTML = dataHtml; dataEl.dataset.h = dataHtml; }
    const cv = el.querySelector("canvas");
    sparkline(cv, c.series || [], cssColor(c.color || "--accent"));
    if (c.series2) sparkline(cv, c.series2, cssColor(c.color2 || "--warn"), true);
  }
  for (const [label, el] of grid._cards) {
    if (!seen.has(label)) { el.remove(); grid._cards.delete(label); }
  }
  const desired = cards.map((c) => c.label).join(",");
  const current = [...grid.children].map((ch) => ch.dataset.label).filter(Boolean).join(",");
  if (desired !== current) {
    for (const c of cards) {
      const el = grid._cards.get(c.label);
      if (el) grid.appendChild(el);
    }
  }
}

/* ---------------- facts ---------------- */
function renderFacts(d) {
  // Deduplicated against the cards above: request totals live under the KV cache gauge
  // (#req-strip) and per-request detail lives in Recent requests; KV/throughput/cache-hit/
  // draft/GPU/host numbers already have their own cards, so they stay out of this list.
  const rows = [];
  rows.push(["Uptime", fmtDuration(d.uptime)]);
  if (d.reqCancelled != null || d.reqExpired != null) {
    rows.push(["Waiting lost", fmtNum(d.reqCancelled, 0) + " cancelled · " + fmtNum(d.reqExpired, 0) + " expired"]);
  }
  // Running/waiting now live under the KV cache gauge (#run-now/#wait-now), and "admitted now"
  // duplicates the running count, so both stay out of this list.
  rows.push(["Busy slots / decode", fmtNum(d.busySlots, 2)]);
  $("facts").innerHTML = rows.map(([k, v]) => "<dt>" + k + "</dt><dd>" + v + "</dd>").join("");
  $("facts-sum").textContent = "updated " + new Date().toLocaleTimeString();
}

/* ---------------- state rendering ---------------- */
function setState(state, label, detail) {
  $("state-pill").dataset.state = state;
  $("state-text").textContent = state;
  $("state-label").textContent = label;
  $("state-detail").textContent = detail || "";
  for (const b of $("state-badges").children) {
    b.classList.toggle("is-on", b.dataset.s === state);
  }
}

let lastData = null;
function renderOnce() {
  if (!lastData) return;
  renderCards(buildCards(lastData));
  renderFacts(lastData);
}

/* ---------------- the API key gate ---------------- */
// The eye button at the right of the field shows the key in clear text and hides it again; the
// gate always opens with the field masked, so a key is never left on screen by accident.
function setKeyVisible(visible) {
  const input = $("key-input");
  const eye = $("key-eye");
  input.type = visible ? "text" : "password";
  eye.dataset.state = visible ? "shown" : "hidden";
  eye.title = visible ? "Hide the API key" : "Show the API key";
  eye.setAttribute("aria-label", eye.title);
  eye.setAttribute("aria-pressed", visible ? "true" : "false");
}
function showGate(msg) {
  $("key-overlay").hidden = false;
  $("key-msg").textContent = msg || "";
  setKeyVisible(false);
  $("key-input").focus();
}
function hideGate() {
  $("key-overlay").hidden = true;
  $("key-msg").textContent = "";
}
async function poll() {
  let res;
  try {
    const headers = {};
    if (apiKey) headers["Authorization"] = "Bearer " + apiKey;
    res = await fetch("/metrics", { headers, cache: "no-store" });
    // Every response carries the build version (set in HttpServer::pre_route).
    const ver = res.headers.get("x-ninfer-version");
    if (ver) serverVersion = ver;
  } catch (e) {
    setState("error", "Metrics unavailable", String(e && e.message ? e.message : e));
    return;
  }
  if (res.status === 401 || res.status === 403) {
    $("key-btn").hidden = false;
    showGate(apiKey ? "the server rejected this key" : "enter the API key of this server");
    setState("error", "API key required", "the server protects /metrics; enter the key below");
    return;
  }
  hideGate();
  if (res.status === 503) {
    setState("idle", "Model loading", "the engine is still warming up; the page retries automatically");
    return;
  }
  if (!res.ok) {
    setState("error", "Metrics unavailable", "GET /metrics returned " + res.status);
    return;
  }
  const text = await res.text();
  const values = parseMetrics(text);
  const d = derive(values);
  // history buffers
  pushHist("speed-decode", d.decodeNow);
  pushHist("speed-prefill", d.prefillNow);
  pushHist("cache-hit", d.cacheHit);
  if (d.hasDraft) pushHist("mtp", d.mtp);
  pushHist("req-rate", d.reqRate);
  pushHist("host-ram", d.hostMemUsed != null ? d.hostMemUsed / 1073741824 : null);
  pushHist("cpu", d.cpu);
  for (const x of d.devices) {
    pushHist("gpu-util-" + x, d.gpu.utilization_percent[x]);
    pushHist("vram-" + x, d.gpu.memory_used_bytes[x] != null ? d.gpu.memory_used_bytes[x] / 1073741824 : null);
    pushHist("temp-" + x, d.gpu.temperature_celsius[x]);
  }
  prev = { t: Date.now(), values };
  lastData = d;
  $("key-btn").hidden = !apiKey;

  // state
  const kvPct = d.kvRatio != null ? d.kvRatio * 100 : 0;
  $("kv-fill").setAttribute("stroke-dasharray", ((d.kvRatio || 0) * 314.2).toFixed(1) + " 314.2");
  $("kv-pct").textContent = d.kvRatio != null ? Math.round(kvPct) + "%" : "–";
  $("kv-sub").textContent = d.kvTokens != null ? fmtNum(d.kvTokens, 0) + " tokens" : "";
  // The old Requests card's numbers, now under the KV cache gauge.
  $("req-strip").innerHTML = d.reqTotal != null
    ? "<b>" + fmtNum(d.reqTotal, 0) + "</b> done · <b>" + fmtNum(d.reqFailed, 0) + "</b> failed · <b>" +
      fmtNum(d.reqRejected, 0) + "</b> rejected" + (d.reqRate != null ? " · " + fmtNum(d.reqRate, 1) + " req/s" : "")
    : "";
  // Current load under the gauge: Running = processing, Waiting = deferred + parked.
  $("run-now").textContent = fmtNum(d.processing, 0);
  $("wait-now").textContent = fmtNum(d.waiting, 0);
  $("run-now").classList.toggle("hot", (d.processing || 0) > 0);
  $("wait-now").classList.toggle("hot", (d.waiting || 0) > 0);
  $("wait-now").title = "deferred " + fmtNum(d.deferred, 0) + " · parked " + fmtNum(d.parked, 0);
  // Busy bar reflects ENGINE ACTIVITY, not KV usage: empty when idle, full while
  // generating — it resets when a round ends. (KV usage alone never resets, because
  // prefix-cache blocks stay resident after a request finishes.)
  const busyNow = (d.processing || 0) > 0;
  $("state-bar").style.width = busyNow ? "100%" : (d.waiting > 0 ? "35%" : "0%");
  $("state-progress").dataset.tone = !busyNow && d.waiting > 0 ? "warn" : "";
  if (d.processing != null && d.processing > 0) {
    setState("generating", "Generating",
      "decode " + fmtNum(d.decodeNow, 1) + " t/s · " + fmtNum(d.processing, 0) +
      " running · " + fmtNum(d.waiting, 0) + " queued");
  } else if (d.waiting > 0) {
    setState("queued", "Queued", fmtNum(d.waiting, 0) + " waiting for admission");
  } else {
    setState("idle", "Waiting for a request",
      "avg decode " + fmtNum(d.decodeAvg, 1) + " t/s · avg prefill " + fmtNum(d.prefillAvg, 0) + " t/s");
  }
  $("source-note").textContent = "data source: GET /metrics · polling every 2 s · last update " +
    new Date().toLocaleTimeString() + " · monitor v" + PAGE_VERSION +
    (serverVersion ? " · server " + serverVersion : "");
  renderOnce();
  await fetchFeeds();
}

/* ---------------- recent requests + model log ---------------- */
// Both feeds come from endpoints that newer builds serve at /monitor/requests and
// /monitor/log (see monitor-dev/ENDPOINTS.md). An older binary answers 404: the page then
// says so instead of breaking, so this document can be served by any build.
const FEED_LIMIT = 20;
function feedHeaders() {
  const headers = { "Accept": "application/json" };
  if (apiKey) headers["Authorization"] = "Bearer " + apiKey;
  return headers;
}
function escHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
function cellHtml(cell, col) {
  const o = cell != null && typeof cell === "object" ? cell : { t: cell };
  const style = o.c ? ' style="color:var(--' + o.c + ')"' : "";
  const t = o.t != null ? o.t : "";
  if (col && col.chip && t) return '<span class="chip"' + style + ">" + escHtml(t) + "</span>";
  return escHtml(String(t));
}
async function fetchRequests() {
  const res = await fetch("/monitor/requests?limit=" + FEED_LIMIT, { headers: feedHeaders(), cache: "no-store" });
  const headEl = $("req-head"), bodyEl = $("req-body");
  if (res.status === 404) {
    $("req-totals").textContent = "not in this build";
    headEl.innerHTML = "";
    bodyEl.innerHTML = '<tr><td class="muted">This build has no /monitor/requests endpoint.</td></tr>';
    return;
  }
  if (!res.ok) throw new Error("requests HTTP " + res.status);
  const vm = await res.json();
  const cols = vm.columns || [];
  const headHtml = "<tr>" + (cols.length
    ? cols.map((c) => "<th" + (c.num ? ' class="num"' : "") + ">" + escHtml(c.label) + "</th>").join("")
    : "<th></th>") + "</tr>";
  if (headEl._h !== headHtml) { headEl.innerHTML = headHtml; headEl._h = headHtml; }
  const rows = vm.rows || [];
  const bodyHtml = rows.length
    ? rows.map((r) => "<tr>" + r.map((cell, i) =>
        "<td" + (cols[i] && cols[i].num ? ' class="num"' : "") + ">" + cellHtml(cell, cols[i]) + "</td>").join("") + "</tr>").join("")
    : '<tr><td colspan="' + (cols.length || 1) + '" class="muted">No requests yet</td></tr>';
  if (bodyEl._h !== bodyHtml) { bodyEl.innerHTML = bodyHtml; bodyEl._h = bodyHtml; }
  $("req-totals").textContent = vm.totals || (rows.length ? rows.length + " recent" : "no requests yet");
}
function logLineCls(line) {
  const sev = line.severity || "";
  if (sev === "error" || /\[error\]/i.test(line.text || "")) return " log-line--err";
  if (sev === "warn" || /\[warn\]/i.test(line.text || "")) return " log-line--warn";
  return "";
}
async function fetchLogs() {
  const res = await fetch("/monitor/log?limit=200", { headers: feedHeaders(), cache: "no-store" });
  const view = $("log-view");
  if (res.status === 404) {
    $("log-source").textContent = "";
    if (!view.querySelector(".log-empty")) view.innerHTML = '<div class="log-empty">This build has no /monitor/log endpoint.</div>';
    return;
  }
  if (!res.ok) throw new Error("log HTTP " + res.status);
  const vm = await res.json();
  $("log-source").textContent = vm.source ? "· " + vm.source : "";
  const fresh = (vm.lines || []).filter((l) => l.seq > logSeq);
  if (fresh.length) {
    const empty = view.querySelector(".log-empty"); if (empty) empty.remove();
    const frag = document.createDocumentFragment();
    for (const l of fresh) {
      logSeq = l.seq;
      const div = document.createElement("div");
      div.className = "log-line" + logLineCls(l);
      div.textContent = l.text != null ? l.text : "";
      frag.appendChild(div);
    }
    view.appendChild(frag);
    while (view.childNodes.length > 400) view.removeChild(view.firstChild);
    if (!logPaused) view.scrollTop = view.scrollHeight;
  } else if (!view.childNodes.length) {
    view.innerHTML = '<div class="log-empty">No log lines yet.</div>';
  }
}
async function fetchFeeds() {
  try { await fetchRequests(); } catch (e) { /* keep the last table; /metrics failures already show a state */ }
  try { await fetchLogs(); } catch (e) { /* keep the last log */ }
}

/* ---------------- chrome ---------------- */
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem(THEME_KEY, t);
}
$("theme-btn").addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  if (lastData) renderOnce(); // sparkline colors follow the theme
});
applyTheme(localStorage.getItem(THEME_KEY) || "dark");

$("key-btn").addEventListener("click", () => showGate(""));
$("key-eye").addEventListener("click", () => {
  setKeyVisible($("key-input").type === "password");
  $("key-input").focus();
});
$("key-save").addEventListener("click", () => {
  apiKey = $("key-input").value.trim();
  if (apiKey) localStorage.setItem(KEY_STORAGE, apiKey);
  else localStorage.removeItem(KEY_STORAGE);
  $("key-msg").textContent = "";
  poll();
});
$("key-clear").addEventListener("click", () => {
  apiKey = "";
  localStorage.removeItem(KEY_STORAGE);
  $("key-input").value = "";
  $("key-btn").hidden = true;
  hideGate();
  poll();
});
$("key-input").addEventListener("keydown", (ev) => { if (ev.key === "Enter") $("key-save").click(); });
$("metric-reset").addEventListener("click", () => {
  cardOrder = [];
  localStorage.removeItem(ORDER_KEY);
  $("metric-reset").hidden = true;
  renderOnce();
});
$("log-pause").addEventListener("click", () => {
  logPaused = !logPaused;
  $("log-pause").textContent = logPaused ? "Resume" : "Pause";
});
window.addEventListener("resize", () => { if (lastData) renderOnce(); });

if (apiKey) $("key-btn").hidden = false;
/* ---------------- tabs (hash routing: #monitor / #chat) ---------------- */
const TAB_KEY = "ninfer-monitor-tab";
function activateTab(name) {
  const isChat = name === "chat";
  $("view-monitor").hidden = isChat;
  $("view-chat").hidden = !isChat;
  document.querySelectorAll(".tab").forEach((b) => { b.dataset.active = b.dataset.tab === name ? "1" : "0"; });
  try { localStorage.setItem(TAB_KEY, name); } catch (e) {}
  if (isChat) {
    if (!chatModel) loadChatModel();
    $("chat-input").focus();
  }
}
document.querySelectorAll(".tab").forEach((b) =>
  b.addEventListener("click", () => { location.hash = b.dataset.tab; }));
window.addEventListener("hashchange", () =>
  activateTab(((location.hash || "").slice(1)) || "monitor"));

/* ---------------- chat tab ----------------
   Same-origin streaming chat against this server's OpenAI-compatible API
   (POST /v1/chat/completions, stream:true) — no new backend endpoint needed;
   the built-in page just calls the engine API it already serves. Reference:
   the 9101 dashboard #chat page (SSE deltas, reasoning block, usage-based
   tok/s, 400-retry fallbacks, localStorage history). */
const CHAT_KEY = "ninfer-monitor.chat";
const CHAT_PARAMS_KEY = "ninfer-monitor.chat-params";
const CHAT_HISTORY_CAP = 60; // messages kept in localStorage / sent back as context
let chatMsgs = [];
let chatStreaming = false;
let chatAbort = null;
let chatStopRequested = false;
let chatModel = "";

function chatParams() {
  return {
    temperature: +$("cp-temp").value || 0,
    top_p: +$("cp-top-p").value || 1,
    top_k: +$("cp-top-k").value || 0,
    max_tokens: +$("cp-max").value || 0,
    seed: $("cp-seed").value !== "" ? +$("cp-seed").value : null,
    thinking: $("cp-thinking").value || "",
  };
}
function saveChatParams() {
  try { localStorage.setItem(CHAT_PARAMS_KEY, JSON.stringify(chatParams())); } catch (e) {}
}
function loadChatParams() {
  let p = null;
  try { p = JSON.parse(localStorage.getItem(CHAT_PARAMS_KEY) || "null"); } catch (e) {}
  if (!p) return;
  if (p.temperature != null) $("cp-temp").value = p.temperature;
  if (p.top_p != null) $("cp-top-p").value = p.top_p;
  if (p.top_k != null) $("cp-top-k").value = p.top_k;
  if (p.max_tokens) $("cp-max").value = p.max_tokens;
  if (p.seed != null) $("cp-seed").value = p.seed;
  if (p.thinking != null) $("cp-thinking").value = p.thinking;
}
function loadChat() {
  try { chatMsgs = JSON.parse(localStorage.getItem(CHAT_KEY) || "[]"); } catch (e) { chatMsgs = []; }
  if (!Array.isArray(chatMsgs)) chatMsgs = [];
  renderChat();
}
function saveChat() {
  try { localStorage.setItem(CHAT_KEY, JSON.stringify(chatMsgs.slice(-CHAT_HISTORY_CAP))); } catch (e) {}
}
async function loadChatModel() {
  try {
    const r = await fetch("/v1/models", { headers: apiKey ? { Authorization: "Bearer " + apiKey } : {} });
    if (!r.ok) return;
    const j = await r.json();
    const id = j.data && j.data[0] && j.data[0].id;
    if (id) {
      chatModel = id;
      $("chat-model").textContent = id;
      $("chat-empty-model").textContent = id;
    }
  } catch (e) { /* keep placeholder */ }
}

/* compact markdown: code fences, tables, inline code, bold (reference md()) */
function md(s) {
  let h = escHtml(s || "");
  const blocks = [];
  h = h.replace(/```([\s\S]*?)```/g, (_, c) => {
    blocks.push("<pre><code>" + c.replace(/^\n/, "") + "</code></pre>");
    return "\u0000C" + blocks.length + "\u0001";
  });
  const lines = h.split("\n");
  const out = [];
  const cells = (l) => l.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  let i = 0;
  while (i < lines.length) {
    if (lines[i].trim().startsWith("|") && lines[i].includes("|")) {
      const block = [];
      while (i < lines.length && lines[i].trim().startsWith("|") && lines[i].includes("|")) { block.push(lines[i]); i++; }
      const sep = cells(block[1] || "");
      if (block.length >= 2 && sep.length && sep.every((x) => /^[\s\-:]+$/.test(x))) {
        out.push("<table><thead><tr>" + cells(block[0]).map((c) => "<th>" + c + "</th>").join("") +
          "</tr></thead><tbody>" + block.slice(2).map((l) =>
            "<tr>" + cells(l).map((c) => "<td>" + c + "</td>").join("") + "</tr>").join("") + "</tbody></table>");
      } else {
        out.push(block.join("\n"));
      }
    } else { out.push(lines[i]); i++; }
  }
  let r = out.join("\n");
  r = r.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  r = r.replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>");
  r = r.replace(/\n/g, "<br>");
  return r.replace(/\u0000C(\d+)\u0001/g, (_, n) => blocks[+n - 1]);
}

const chatTimeStr = (ms) => new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
function chatMetaText(m) {
  const t = m.tokens != null ? Number(m.tokens).toLocaleString() + " tokens" : null;
  const r = m.rate != null ? m.rate.toFixed(1) + " tok/s" : null;
  return [t, r].filter(Boolean).join(" · ");
}
function msgEl(m) {
  const el = document.createElement("div");
  el.className = "msg msg--" + m.role;
  if (m.role === "user") {
    el.innerHTML = '<div class="bubble"></div><div class="msg__meta"><span>You' +
      (m.time ? " · " + chatTimeStr(m.time) : "") + "</span></div>";
    el.querySelector(".bubble").textContent = m.text;
    return el;
  }
  let inner = "";
  if (m.reasoning) {
    inner += '<details class="think"' + (m.streaming && !m.text ? " open" : "") +
      '><summary>Thought for a while</summary><div class="thinking"></div></details>';
  }
  inner += '<div class="bubble"></div><div class="msg__meta"><span class="meta-text"></span>' +
    '<button type="button" class="btn btn--secondary" title="Copy">⧉ copy</button></div>';
  el.innerHTML = inner;
  el.querySelector(".bubble").innerHTML = md(m.text || "");
  if (m.reasoning) el.querySelector(".thinking").textContent = m.reasoning;
  el.querySelector(".meta-text").textContent = chatMetaText(m);
  if (m.text) el.querySelector(".msg__meta .btn").onclick = () => navigator.clipboard.writeText(m.text);
  return el;
}
function renderChat() {
  const box = $("chat-msgs");
  box.innerHTML = "";
  $("chat-empty").hidden = chatMsgs.length > 0;
  for (const m of chatMsgs) box.appendChild(msgEl(m));
  $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;
}

async function chatSend() {
  if (chatStreaming) return;
  const text = $("chat-input").value.trim();
  if (!text) return;
  if (!apiKey) { showGate("enter the API key to chat"); return; }
  $("chat-input").value = "";
  chatMsgs.push({ role: "user", text, time: Date.now() });
  const reply = { role: "assistant", text: "", reasoning: "", time: Date.now(), streaming: true };
  chatMsgs.push(reply);
  renderChat();
  const el = $("chat-msgs").lastElementChild;
  const bodyEl = el.querySelector(".bubble");
  const thinkEl = el.querySelector(".thinking");
  const thinkDet = el.querySelector("details.think");
  const metaEl = el.querySelector(".meta-text");
  bodyEl.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
  chatStreaming = true; chatStopRequested = false;
  $("chat-stop-btn").hidden = false; $("chat-send-btn").disabled = true;

  const p = chatParams();
  const body = {
    model: chatModel || "default",
    messages: chatMsgs.slice(-CHAT_HISTORY_CAP)
      .filter((m) => m.text != null && m.text !== "")
      .map((m) => ({ role: m.role, content: m.text })),
    stream: true,
    stream_options: { include_usage: true },
    temperature: p.temperature,
    top_p: p.top_p,
    ...(p.top_k ? { top_k: p.top_k } : {}),
    ...(p.max_tokens ? { max_tokens: p.max_tokens } : {}),
    ...(p.seed != null ? { seed: p.seed } : {}),
    ...(p.thinking ? { reasoning_effort: p.thinking } : {}),
  };
  chatAbort = new AbortController();
  let firstAt = null, usageTokens = null;
  let firstByteTimedOut = false, stalled = false, timer = null;
  const arm = (ms) => { clearTimeout(timer); timer = setTimeout(() => { stalled = true; chatAbort.abort(); }, ms); };
  const estTokens = (s) => {
    const cjk = (s.match(/[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]/g) || []).length;
    return cjk + Math.ceil((s.length - cjk) / 4);
  };
  const showRate = () => {
    if (!firstAt) return;
    const s = (performance.now() - firstAt) / 1000;
    const n = usageTokens != null ? usageTokens : estTokens(reply.reasoning + reply.text);
    reply.rate = n && s > 0.25 ? n / s : null;
    reply.tokens = usageTokens != null ? usageTokens : estTokens(reply.text);
    metaEl.textContent = chatMetaText(reply);
  };
  const post = (payload) => fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: "Bearer " + apiKey },
    body: JSON.stringify(payload),
    signal: chatAbort.signal,
  });
  try {
    let res = await post(body);
    // Upstream quirks, same fallbacks as the reference dashboard:
    // 400 mentioning reasoning_effort -> drop the field and retry once.
    if (res.status === 400 && body.reasoning_effort) {
      let msg = ""; try { msg = (await res.clone().text()) || ""; } catch (e) {}
      if (/reasoning.?effort/i.test(msg)) { delete body.reasoning_effort; res = await post(body); }
    }
    // 400 mentioning stream_options -> drop it and retry (rate falls back to estimation).
    if (res.status === 400 && body.stream_options) {
      let msg = ""; try { msg = (await res.clone().text()) || ""; } catch (e) {}
      if (/stream.?options|include.?usage/i.test(msg)) { delete body.stream_options; res = await post(body); }
    }
    if (!res.ok || !res.body) throw new Error("HTTP " + res.status);
    const reader = res.body.getReader();
    arm(20000); // first token can be slow (long prompt / cold start)
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const rd = await reader.read();
      if (rd.done) break;
      arm(20000); // any data (incl. SSE heartbeats) renews the watchdog
      buf += dec.decode(rd.value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) !== -1) {
        const line = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;
        try {
          const j = JSON.parse(payload);
          if (j.usage && j.usage.completion_tokens != null) usageTokens = j.usage.completion_tokens;
          const d = j.choices && j.choices[0] && j.choices[0].delta;
          if (!d) continue;
          if (d.reasoning_content) {
            if (!firstAt) firstAt = performance.now();
            reply.reasoning += d.reasoning_content;
            if (thinkEl) thinkEl.textContent = reply.reasoning;
          }
          if (d.content) {
            if (!firstAt) firstAt = performance.now();
            reply.text += d.content;
            bodyEl.innerHTML = md(reply.text);
          }
          showRate();
        } catch (err) { /* skip malformed chunk */ }
      }
      $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;
    }
    if (!reply.text) bodyEl.innerHTML = "";
  } catch (e) {
    clearTimeout(timer);
    const reason = chatStopRequested ? "stopped"
      : firstByteTimedOut ? "no response within 15s (server down or proxy unreachable)"
      : stalled ? "stream stalled (>20s without data), interrupted"
      : (e.name === "AbortError" ? "request interrupted" : "request failed") + ": " + e.message;
    const note = "*(error: " + reason + ")*";
    reply.text = reply.text ? reply.text + "\n\n" + note : note;
    bodyEl.innerHTML = md(reply.text);
  }
  clearTimeout(timer);
  showRate();
  reply.streaming = false;
  chatStreaming = false;
  $("chat-stop-btn").hidden = true; $("chat-send-btn").disabled = false;
  if (reply.text) {
    const copyBtn = el.querySelector(".msg__meta .btn");
    if (copyBtn) copyBtn.onclick = () => navigator.clipboard.writeText(reply.text);
  }
  saveChat();
  $("chat-input").focus();
}

$("chat-composer").addEventListener("submit", (e) => { e.preventDefault(); chatSend(); });
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); chatSend(); }
});
$("chat-stop-btn").onclick = () => { chatStopRequested = true; if (chatAbort) chatAbort.abort(); };
$("chat-new-btn").onclick = () => {
  if (chatStreaming) return;
  chatMsgs = [];
  try { localStorage.removeItem(CHAT_KEY); } catch (e) {}
  renderChat();
  $("chat-input").focus();
};
$("chat-export-btn").onclick = () => {
  const mdText = chatMsgs.map((m) =>
    (m.role === "user" ? "**You**\n\n" : "**Assistant**\n\n") + (m.text || "")).join("\n\n---\n\n");
  const blob = new Blob(["# Chat export\n\n" + mdText + "\n"], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "chat-export.md";
  a.click();
  URL.revokeObjectURL(a.href);
};
$("chat-params-btn").onclick = () => { const el = $("chat-params"); el.hidden = !el.hidden; };
["cp-temp", "cp-top-p", "cp-top-k", "cp-max", "cp-seed", "cp-thinking"].forEach((id) =>
  $(id).addEventListener("change", saveChatParams));
loadChatParams();
loadChat();
if (apiKey) loadChatModel();

// The gate is the first screen: a server with an API key asks for it before it shows anything.
if (!apiKey) showGate("enter the API key of this server");
activateTab(((location.hash || "").slice(1)) || localStorage.getItem(TAB_KEY) || "monitor");
poll();
setInterval(poll, POLL_MS);
</script>
</body>
</html>
)NINFER_MON";

} // namespace ninfer::serve
