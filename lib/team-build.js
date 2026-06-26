// team-build.js — fast, in-process multi-agent "team" coordination for agent-chat.
//
// Given a build task (intent + acceptance checks), run a CODER → REVIEWER → REVISE
// loop as direct OpenAI-compatible LLM calls (e.g. Ollama Cloud), and return a file
// manifest. This is the lightweight alternative to the tmux CLI-agent path: real
// multi-agent coordination, but seconds instead of minutes — so a caller (e.g.
// OpenFab) can stay thin glue (POST the task, harvest {files}) instead of
// orchestrating agents itself.
//
// Config comes from env (no per-agent subconscious state needed):
//   TEAM_LLM_ENDPOINT | OPENFAB_OLLAMA_URL | AGENTCHAT_LLM_URL | SUBCONSCIOUS_LLM_ENDPOINT
//   TEAM_LLM_MODEL    | OPENFAB_OLLAMA_MODEL | AGENTCHAT_LLM_MODEL | SUBCONSCIOUS_LLM_MODEL
//   TEAM_LLM_KEY      | OPENFAB_OLLAMA_KEY | AGENTCHAT_LLM_KEY | SUBCONSCIOUS_LLM_KEY

function firstNonEmpty(...vals) {
  for (const v of vals) { if (typeof v === 'string' && v.trim()) return v.trim(); }
  return '';
}

function normalizeChatEndpoint(url) {
  const raw = url.replace(/\/+$/, '');
  if (raw.endsWith('/chat/completions')) return raw;
  if (raw.endsWith('/v1')) return `${raw}/chat/completions`;
  return `${raw}/v1/chat/completions`;
}

export function resolveTeamLlmConfig(env = process.env) {
  const endpointRaw = firstNonEmpty(
    env.TEAM_LLM_ENDPOINT, env.OPENFAB_OLLAMA_URL, env.AGENTCHAT_LLM_URL,
    env.SUBCONSCIOUS_LLM_ENDPOINT, 'http://localhost:11434');
  return {
    endpoint: normalizeChatEndpoint(endpointRaw),
    model: firstNonEmpty(env.TEAM_LLM_MODEL, env.OPENFAB_OLLAMA_MODEL,
      env.AGENTCHAT_LLM_MODEL, env.SUBCONSCIOUS_LLM_MODEL, 'qwen3-coder:480b-cloud'),
    apiKey: firstNonEmpty(env.TEAM_LLM_KEY, env.OPENFAB_OLLAMA_KEY,
      env.AGENTCHAT_LLM_KEY, env.SUBCONSCIOUS_LLM_KEY),
    timeoutMs: Number(env.TEAM_LLM_TIMEOUT_MS) || 120000,
    maxTokens: Number(env.TEAM_LLM_MAX_TOKENS) || 6000,
  };
}

async function callLlm(cfg, system, user) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), cfg.timeoutMs);
  try {
    const headers = { 'Content-Type': 'application/json' };
    if (cfg.apiKey) headers.Authorization = `Bearer ${cfg.apiKey}`;
    const resp = await fetch(cfg.endpoint, {
      method: 'POST', headers, signal: controller.signal,
      body: JSON.stringify({
        model: cfg.model, temperature: 0, max_tokens: cfg.maxTokens, stream: false,
        messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
      }),
    });
    if (!resp.ok) throw new Error(`llm http ${resp.status}: ${(await resp.text().catch(() => '')).slice(0, 200)}`);
    const json = await resp.json();
    const content = json?.choices?.[0]?.message?.content;
    if (!content) throw new Error('llm response missing choices[0].message.content');
    return content;
  } finally { clearTimeout(timer); }
}

function parseJson(text) {
  let t = String(text).trim();
  const fence = t.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence) t = fence[1].trim();
  try { return JSON.parse(t); } catch {}
  const i = t.indexOf('{'), j = t.lastIndexOf('}');
  if (i >= 0 && j > i) { try { return JSON.parse(t.slice(i, j + 1)); } catch {} }
  throw new Error('could not parse JSON from model reply');
}

const FILES_SHAPE = `Respond with ONLY one JSON object, no prose, no code fences:
{"files": {"<relpath>": "<full file contents>", ...}, "notes": "<one line>"}`;

function taskBlock({ intent, target_dir, language, acceptance }) {
  const td = target_dir || 'app';
  const checks = (acceptance || []).map((c, i) => `  ${i + 1}. ${c}`).join('\n') || '  (none)';
  return `TASK: ${intent}
LANGUAGE: ${language || 'any suitable'}
TARGET DIRECTORY (all paths under it): ${td}/
ACCEPTANCE CHECKS (your code MUST make every one pass; exit 0 = pass):
${checks}`;
}

/**
 * Run the coder → reviewer → revise team. Returns { files, notes, review, rounds }.
 * `log(msg)` is optional (progress).
 */
export async function runTeamBuild(task, opts = {}) {
  if (!task || !task.intent) throw new Error('team-build: { intent } is required');
  const cfg = resolveTeamLlmConfig(opts.env || process.env);
  if (task.model) cfg.model = task.model;
  const log = typeof opts.log === 'function' ? opts.log : () => {};
  const ev = typeof opts.onEvent === 'function' ? opts.onEvent : async () => {};
  const td = task.target_dir || 'app';
  const tb = taskBlock(task);

  // 1) CODER
  log('coder: generating');
  await ev({ type: 'coder_start' });
  const coderOut = parseJson(await callLlm(cfg,
    'You are a senior CODER agent. Implement the task in full. Use only the standard library; assume nothing is installed.',
    `${tb}\n\nPaths must start with "${td}/". Include EVERY file your code references (e.g. if a server reads index.html, also create index.html).
CRITICAL — the acceptance checks are shell commands run literally against your files. When a check greps for an exact string (e.g. \`grep -F '<textarea id="entry-input">'\`), your file MUST contain that EXACT string, verbatim — same tag, same id, same attributes. Use the exact identifiers the checks name.
${FILES_SHAPE}`));
  let files = coderOut.files || {};
  let notes = coderOut.notes || '';
  await ev({ type: 'coder_done', files: Object.keys(files).length });

  // 2) REVIEWER (independent — critiques, does NOT write code)
  log('reviewer: critiquing');
  const filesDump = Object.entries(files).map(([p, c]) => `--- ${p} ---\n${c}`).join('\n\n').slice(0, 24000);
  let review = { issues: [], ok: true };
  try {
    review = parseJson(await callLlm(cfg,
      'You are a strict, independent REVIEWER agent. You do NOT write code — you find concrete bugs, missing files, and unmet acceptance checks.',
      `${tb}\n\nFILES PRODUCED BY THE CODER:\n${filesDump}\n\nMENTALLY RUN each acceptance check against the files above, character by character. A check that greps for a literal string FAILS unless that EXACT string is present somewhere in the named file — a different id, tag, or attribute order does NOT count. For every check that would fail, emit an issue naming the exact literal the file is missing.\n\nReply with ONLY JSON: {"ok": <true ONLY if every acceptance check would pass verbatim and the code runs>, "issues": ["<exact literal/string missing and in which file>", ...]}`));
  } catch (e) { log(`reviewer: parse failed (${e.message}); skipping revise`); }
  await ev({ type: 'review_done', ok: review.ok !== false, issues: (review.issues || []).length });

  // 3) REVISE (coder applies the reviewer's fixes)
  let rounds = 1;
  if (review && review.ok === false && Array.isArray(review.issues) && review.issues.length) {
    log(`revise: coder addressing ${review.issues.length} issue(s)`);
    const issues = review.issues.map((s, i) => `  ${i + 1}. ${s}`).join('\n');
    const revOut = parseJson(await callLlm(cfg,
      'You are the CODER agent. Apply the reviewer\'s fixes and return the COMPLETE corrected file set.',
      `${tb}\n\nCURRENT FILES:\n${filesDump}\n\nREVIEWER ISSUES TO FIX:\n${issues}\n\nReturn the full corrected manifest. ${FILES_SHAPE}`));
    if (revOut.files && Object.keys(revOut.files).length) { files = revOut.files; notes = revOut.notes || notes; rounds = 2; }
    await ev({ type: 'revise_done' });
  }

  // normalize: ensure every path is under target_dir
  const norm = {};
  for (const [p, c] of Object.entries(files)) {
    const rel = p.startsWith(`${td}/`) ? p : `${td}/${p.replace(/^\/+/, '')}`;
    norm[rel] = c;
  }
  await ev({ type: 'done', files: Object.keys(norm).length, rounds });
  return { files: norm, notes, review, rounds, model: cfg.model };
}
