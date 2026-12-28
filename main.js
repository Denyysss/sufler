const electron = require("electron");
const fs = require("node:fs");
const path = require("node:path");
const url = require("node:url");
const child_process = require("node:child_process");
const net = require("node:net");
const crypto = require("node:crypto");
const os = require("node:os");
const zlib = require("node:zlib");

// Paths
const PROJECT_DIR = __dirname;
const DATA_DIR = path.join(PROJECT_DIR, "data");
const SESSIONS_DIR = path.join(DATA_DIR, "sessions");
fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(SESSIONS_DIR, { recursive: true });

const CONFIG_PATH = path.join(DATA_DIR, "config.json");
const PROFILES_PATH = path.join(DATA_DIR, "profiles.json");
const STATS_PATH = path.join(DATA_DIR, "stats.json");
const LEGACY_KNOWLEDGE_PATH = path.join(PROJECT_DIR, "knowledge.json");

// ============================================================================
// Persistent Token & Usage Statistics
// ============================================================================
function createEmptyStats() {
  return {
    totalRequests: 0,
    totalInputTokens: 0,
    totalOutputTokens: 0,
    totalAsrRequests: 0,
    totalAsrSeconds: 0,
    byProvider: {},
    byDay: {},
    recent: []
  };
}

let usageStats = (() => {
  try {
    if (fs.existsSync(STATS_PATH)) {
      const parsed = JSON.parse(fs.readFileSync(STATS_PATH, "utf8").replace(/^\uFEFF/, ""));
      return { ...createEmptyStats(), ...parsed };
    }
  } catch {}
  return createEmptyStats();
})();

let sessionStats = {
  startedAt: Date.now(),
  requests: 0,
  inputTokens: 0,
  outputTokens: 0,
  asrRequests: 0,
  asrSeconds: 0,
  firstTokenSumMs: 0,
  firstTokenCount: 0
};

function saveStats() {
  try {
    fs.writeFileSync(STATS_PATH, JSON.stringify(usageStats, null, 2), "utf8");
  } catch (e) {
    console.warn("saveStats failed:", e);
  }
}

function todayKey() {
  const d = new Date();
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function estimateTokens(text) {
  const s = String(text || "");
  if (!s) return 0;
  return Math.max(1, Math.ceil(s.length / 3.2));
}

function recordLlmUsage({ provider, model, kind, inputTokens, outputTokens, firstTokenMs, totalMs, estimated, racedWin }) {
  const inTok = Math.max(0, Math.round(Number(inputTokens) || 0));
  const outTok = Math.max(0, Math.round(Number(outputTokens) || 0));
  const ftMs = Math.max(0, Math.round(Number(firstTokenMs) || 0));
  const totMs = Math.max(0, Math.round(Number(totalMs) || 0));
  const provKey = String(provider || "unknown").toLowerCase();
  const day = todayKey();

  usageStats.totalRequests += 1;
  usageStats.totalInputTokens += inTok;
  usageStats.totalOutputTokens += outTok;

  if (!usageStats.byProvider[provKey]) {
    usageStats.byProvider[provKey] = { requests: 0, inputTokens: 0, outputTokens: 0, firstTokenSumMs: 0, totalLatencyMs: 0, wins: 0 };
  }
  const pRec = usageStats.byProvider[provKey];
  pRec.requests += 1;
  pRec.inputTokens += inTok;
  pRec.outputTokens += outTok;
  pRec.firstTokenSumMs += ftMs;
  pRec.totalLatencyMs += totMs;
  if (racedWin) pRec.wins = (pRec.wins || 0) + 1;

  if (!usageStats.byDay[day]) {
    usageStats.byDay[day] = { requests: 0, inputTokens: 0, outputTokens: 0, asrRequests: 0 };
  }
  usageStats.byDay[day].requests += 1;
  usageStats.byDay[day].inputTokens += inTok;
  usageStats.byDay[day].outputTokens += outTok;

  usageStats.recent.unshift({
    ts: Date.now(),
    provider: provKey,
    model: String(model || ""),
    kind: String(kind || "quick"),
    inputTokens: inTok,
    outputTokens: outTok,
    firstTokenMs: ftMs,
    totalMs: totMs,
    estimated: !!estimated
  });
  if (usageStats.recent.length > 30) usageStats.recent.length = 30;

  sessionStats.requests += 1;
  sessionStats.inputTokens += inTok;
  sessionStats.outputTokens += outTok;
  if (ftMs > 0) {
    sessionStats.firstTokenSumMs += ftMs;
    sessionStats.firstTokenCount += 1;
  }

  saveStats();
}

function recordAsrUsage(pcm, _engine) {
  const secs = pcm && pcm.length ? pcm.length / 16000 : 0;
  const day = todayKey();
  usageStats.totalAsrRequests += 1;
  usageStats.totalAsrSeconds = Number((usageStats.totalAsrSeconds + secs).toFixed(1));
  if (!usageStats.byDay[day]) {
    usageStats.byDay[day] = { requests: 0, inputTokens: 0, outputTokens: 0, asrRequests: 0 };
  }
  usageStats.byDay[day].asrRequests = (usageStats.byDay[day].asrRequests || 0) + 1;
  sessionStats.asrRequests += 1;
  sessionStats.asrSeconds = Number((sessionStats.asrSeconds + secs).toFixed(1));
  saveStats();
}

// Existing Copilot paths for zero-config reuse of Whisper CUDA & API key
const COPILOT_ROAMING = path.join(process.env.APPDATA || path.join(os.homedir(), "AppData", "Roaming"), "copilot");
const COPILOT_SECRETS = path.join(COPILOT_ROAMING, "secrets.bin");
const COPILOT_ASR_DIR = path.join(COPILOT_ROAMING, "asr");

const DEFAULT_CONFIG = {
  provider: "gemini", // "gemini" | "openai" | "groq" | "ollama"
  apiKey: "",
  model: "gemini-3.5-flash-lite",
  customBaseUrl: "https://api.openai.com/v1",
  fallback: {
    enabled: true,
    provider: "groq", // "groq" | "gemini" | "openai" | "ollama"
    model: "llama-3.3-70b-versatile",
    apiKey: "",
    customBaseUrl: "https://api.openai.com/v1"
  },
  activeProfileId: "lab-defense",
  language: "uk", // Whisper recognition lang: "uk" | "en" | "ru"
  answerLang: "uk", // "uk" | "en" | "ru" | "auto"
  autoAnswer: true,
  answerAllRemote: true,
  answerMicQuestions: false,
  asrEngine: "auto", // "auto" (Groq cloud if key exists, else local) | "groq" | "local"
  clipboardMode: false, // auto-answer whatever the user copies with Ctrl+C
  mergeDelayMs: 1100, // wait for the speaker to finish a question that has pauses
  useKnowledge: true,
  scanReportImages: true, // Analyze embedded screenshots inside .docx lab reports via Gemini Vision
  studentDefenseMode: true, // Natural spoken student style + "💡 На пальцях" explanation
  predictFollowUps: false, // Disabled by default for faster answers & lower token usage
  raceProviders: true, // Fire primary + fallback simultaneously and keep whichever emits first token fastest
  customRolePrompt: "Ти — мій особистий розумний ШІ-суфлер для захисту лабораторних робіт, іспитів, технічних співбесід і онлайн-зустрічей (Zoom / Google Meet / Teams). Відповідай чітко, по суті, від першої особи (так, щоб я міг одразу природно прочитати це вголос). Якщо питання теоретичне або практичне — ЗАВЖДИ давай повну, точну і зрозумілу відповідь зі своїх знань, навіть якщо цього немає у завантажених файлах! Ніколи не пиши '[немає у файлі]'.",
  vocabulary: [
    "алгоритм", "функція", "клас", "база даних", "запит", "сервер", "клієнт",
    "протокол", "схема", "таблиця", "рисунок", "висновок", "формула",
    "Python", "JavaScript", "TypeScript", "SQL", "Docker", "Git", "API"
  ],
  overlay: {
    opacity: 0.93,
    fontScale: 1.0,
    protect: true,
    pinned: true,
    cameraMode: false,
    framelessGhost: false,
    voiceFollow: true,
    bounds: null,
    savedCornerBounds: null
  },
  shortcuts: {
    toggleOverlay: "Control+Alt+H",
    toggleListen: "Control+Alt+L",
    answerNow: "Control+Alt+Enter",
    deepAnswer: "Control+Alt+E",
    defenseIntro: "Control+Alt+D",
    autoScroll: "Control+Alt+P",
    clipboardToggle: "Control+Alt+C",
    simplifyAnswer: "Control+Alt+Q",
    snapScreen: "Control+Alt+S",
    clickThrough: "Control+Alt+X",
    toggleGhostFrame: "Control+Alt+G",
    panic: "Control+Alt+Backspace",
    clearBoard: "Control+Alt+N",
    scrollUp: "Control+Alt+Up",
    scrollDown: "Control+Alt+Down"
  }
};

function loadConfig() {
  let cfg = structuredClone(DEFAULT_CONFIG);
  if (fs.existsSync(CONFIG_PATH)) {
    try {
      const saved = JSON.parse(fs.readFileSync(CONFIG_PATH, "utf8"));
      cfg = {
        ...cfg,
        ...saved,
        fallback: { ...cfg.fallback, ...(saved.fallback || {}) },
        overlay: { ...cfg.overlay, ...(saved.overlay || {}) },
        shortcuts: { ...cfg.shortcuts, ...(saved.shortcuts || {}) }
      };
    } catch {}
  }
  return cfg;
}

function saveConfig(cfg) {
  fs.writeFileSync(CONFIG_PATH, JSON.stringify(cfg, null, 2), "utf8");
}

// Import API key from existing Copilot DPAPI secrets on first startup
function dpapiUnprotect(buf) {
  try {
    const b64 = buf.toString("base64");
    const ps = `Add-Type -AssemblyName System.Security; $b = [Convert]::FromBase64String('${b64}'); $u = [System.Security.Cryptography.ProtectedData]::Unprotect($b, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser); [Convert]::ToBase64String($u)`;
    const out = child_process.execFileSync("powershell.exe", ["-NoProfile", "-Command", ps], { encoding: "utf8", windowsHide: true }).trim();
    return Buffer.from(out, "base64");
  } catch {
    return null;
  }
}

function tryImportCopilotSecret(cfg) {
  if (cfg.apiKey && cfg.apiKey.trim().length > 5) return cfg;
  try {
    const localStatePath = path.join(COPILOT_ROAMING, "Local State");
    if (fs.existsSync(COPILOT_SECRETS) && fs.existsSync(localStatePath)) {
      const ls = JSON.parse(fs.readFileSync(localStatePath, "utf8"));
      const encKeyB64 = ls?.os_crypt?.encrypted_key;
      if (encKeyB64) {
        const encKey = Buffer.from(encKeyB64, "base64").subarray(5);
        const masterKey = dpapiUnprotect(encKey);
        if (masterKey && masterKey.length === 32) {
          const blobs = JSON.parse(fs.readFileSync(COPILOT_SECRETS, "utf8"));
          for (const [k, b64] of Object.entries(blobs)) {
            if (!k.startsWith("provider:")) continue;
            const raw = Buffer.from(b64, "base64");
            const nonce = raw.subarray(3, 15);
            const tag = raw.subarray(raw.length - 16);
            const ct = raw.subarray(15, raw.length - 16);
            const decipher = crypto.createDecipheriv("aes-256-gcm", masterKey, nonce);
            decipher.setAuthTag(tag);
            const decrypted = Buffer.concat([decipher.update(ct), decipher.final()]).toString("utf8").trim();
            if (decrypted) {
              cfg.apiKey = decrypted;
              if (decrypted.startsWith("AIza")) cfg.provider = "gemini";
              else if (decrypted.startsWith("gsk_")) cfg.provider = "groq";
              else if (decrypted.startsWith("sk-")) cfg.provider = "openai";
              saveConfig(cfg);
              break;
            }
          }
        }
      }
    }
  } catch (e) {
    console.error("Failed to import Copilot secret:", e);
  }
  return cfg;
}

// ============================================================================
// Profiles & Multi-Document Knowledge Base (.docx, .pdf, .txt, .md)
// ============================================================================
let profiles = [];

function createDefaultProfiles(legacyChunks) {
  const taggedLegacy = (legacyChunks || []).map((c) => ({
    id: c.id || crypto.randomUUID(),
    docName: c.docName || "Конспект",
    section: c.section || "Конспект",
    text: c.text
  }));

  return [
    {
      id: "lab-defense",
      name: "🎓 Захист лабораторних",
      answerLang: "uk",
      rolePrompt: DEFAULT_CONFIG.customRolePrompt,
      vocabulary: DEFAULT_CONFIG.vocabulary,
      chunks: taggedLegacy
    },
    {
      id: "coding-it",
      name: "💻 Технічна співбесіда / Проєкт",
      answerLang: "uk",
      rolePrompt: "Ти — досвідчений Software Engineer, який допомагає мені на технічній співбесіді або захисті проєкту. Відповідай від першої особи, чітко, практично, з поясненням складності алгоритмів (Big-O), архітектури та короткими прикладами коду за потреби. Не обмежуйся резюме — відповідай на будь-які теоретичні й практичні питання.",
      vocabulary: [
        "Python", "JavaScript", "TypeScript", "React", "Node.js", "SQL", "PostgreSQL",
        "Docker", "Kubernetes", "REST API", "GraphQL", "ООП", "алгоритм", "асимптотика",
        "хеш-таблиця", "індекс", "транзакція", "асинхронність", "Git"
      ],
      chunks: []
    },
    {
      id: "english-b2",
      name: "🇬🇧 English Interview (B2 + Переклад)",
      answerLang: "en",
      rolePrompt: "You are my real-time English interview copilot. Write natural, confident spoken answers in clear B2-level English in first person so I can read them aloud effortlessly. Right below the main English spoken sentences, add a brief 1-line Ukrainian translation in parentheses `(🇺🇦 Переклад: ...)` so I immediately understand every nuance.",
      vocabulary: [
        "experience", "architecture", "microservice", "database", "performance",
        "scalability", "deployment", "Kubernetes", "Docker", "PostgreSQL", "React", "Python"
      ],
      chunks: []
    }
  ];
}

function loadProfiles() {
  if (fs.existsSync(PROFILES_PATH)) {
    try {
      const data = JSON.parse(fs.readFileSync(PROFILES_PATH, "utf8"));
      if (Array.isArray(data) && data.length > 0) {
        profiles = data;
        return;
      }
    } catch {}
  }
  let legacy = [];
  if (fs.existsSync(LEGACY_KNOWLEDGE_PATH)) {
    try {
      legacy = JSON.parse(fs.readFileSync(LEGACY_KNOWLEDGE_PATH, "utf8"));
    } catch {}
  }
  profiles = createDefaultProfiles(legacy);
  saveProfiles();
}

function saveProfiles() {
  fs.writeFileSync(PROFILES_PATH, JSON.stringify(profiles, null, 2), "utf8");
}

function getActiveProfile() {
  return profiles.find((p) => p.id === config.activeProfileId) || profiles[0];
}

// Bilingual & technical lab synonyms so "де трасування" also matches "tracert", and "малюнок 3" matches "Рисунок 3" / "Рис. 3"
const LAB_SYNONYMS = [
  ["малюн", "мал", "рисун", "рис", "скрін", "зображ", "ілюстр", "схем", "figure", "fig"],
  ["таблиц", "табл", "table"],
  ["сторін", "стор", "page"],
  ["трасув", "tracert", "traceroute", "маршрут"],
  ["пінг", "ping", "доступн", "відгук"],
  ["wireshark", "сніфер", "пакет", "перехопл", "трафік"],
  ["ipconfig", "ifconfig", "інтерфейс", "мережев", "маска", "шлюз"],
  ["виснов", "результат", "підсум"],
  ["код", "лістинг", "програм", "скрипт", "алгоритм"]
];

function searchKnowledgeInList(chunks, query, topK = 7) {
  if (!chunks.length || !query) return [];

  const qLower = query.toLowerCase();
  const rawTokens = qLower.match(/[\p{L}\p{N}.]+/gu) || [];
  const queryNumbers = (qLower.match(/\b\d+(?:[.,]\d+)?\b/g) || []).map((n) => n.replace(",", "."));

  const stems = new Set();
  for (const tok of rawTokens) {
    const clean = tok.replace(/^\.+|\.+$/g, "");
    if (clean.length <= 2 && !/^\d+$/.test(clean)) continue;
    const stem = clean.length > 6 && /[а-яіїєґ]/i.test(clean) ? clean.slice(0, 5) : clean.length > 7 ? clean.slice(0, 6) : clean;
    stems.add(stem);
    for (const group of LAB_SYNONYMS) {
      if (group.some((g) => clean.startsWith(g) || g.startsWith(stem))) {
        for (const syn of group) stems.add(syn);
      }
    }
  }

  const asksFigure = /(малюн|мал\.|рисун|рис\.|скрін|зображ|схем|таблиц|табл\.)/iu.test(qLower);
  const asksPage = /(сторін|стор\.|де саме|де ви|покажіт|у звіті|в звіті)/iu.test(qLower);

  const scored = chunks.map((c) => {
    const headerLower = `${c.docName || ""} ${c.section || ""} ${(c.figures || []).join(" ")}`.toLowerCase();
    const bodyLower = (c.text || "").toLowerCase();
    const fullLower = `${headerLower} ${bodyLower}`;
    let score = 0;

    for (const st of stems) {
      if (fullLower.includes(st)) {
        score += headerLower.includes(st) ? 2.2 : 1.0;
      }
    }

    for (const num of queryNumbers) {
      if (asksPage && String(c.page) === num) score += 6;
      const figRe = new RegExp(`(?:рисунок|рис\\.?|малюнок|мал\\.?|скріншот|зображення|таблиця|табл\\.?|№|#)\\s*${num.replace(".", "\\.")}(?!\\d)`, "iu");
      if (figRe.test(fullLower)) score += asksFigure ? 7 : 4;
    }

    if (asksFigure && (c.figures || []).length > 0 && score > 0) {
      score += 1.5;
    }

    return { chunk: c, score };
  });

  return scored
    .filter((s) => s.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map((s) => s.chunk);
}

function searchKnowledge(query, topK = 7) {
  const prof = getActiveProfile();
  return searchKnowledgeInList(prof?.chunks || [], query, topK);
}

// ============================================================================
// Exact Page, Figure & Screenshot Lab Report Indexer (.docx, .pdf, .txt, .md)
// ============================================================================
const CAPTION_LINE_RE = /(?:^|\s)((?:Рисунок|Рис\.?|Малюнок|Мал\.?|Скріншот|Зображення|Таблиця|Табл\.?|Лістинг|Схема|Графік|Додаток|Figure|Fig\.?)\s*[№#]?\s*\d+(?:[.,-]\d+)*(?:\s*[—–\-:.]\s*[^\n]{2,110})?)/giu;
const HEADING_LINE_RE = /^(?:#{1,6}\s+.+|(?:Мета|Тема|Завдання|Хід роботи|Хід виконання|Висновок|Висновки|Контрольні питання|Теоретичні відомості|Порядок виконання|Розділ|Частина)\b[^\n]{0,85}|(?:\d+\.(?:\d+\.?)?)\s+[A-ZА-ЯІЇЄҐ][^\n]{2,85})$/iu;

async function parsePdfBufferToPages(buffer) {
  // Polyfill browser geometry globals required by pdfjs-dist in Node/Electron main process
  if (typeof globalThis.DOMMatrix === "undefined") {
    globalThis.DOMMatrix = class DOMMatrix {
      constructor(init) {
        const vals = Array.isArray(init) && init.length >= 6 ? init : [1, 0, 0, 1, 0, 0];
        [this.a, this.b, this.c, this.d, this.e, this.f] = vals;
        this.m11 = this.a; this.m12 = this.b;
        this.m21 = this.c; this.m22 = this.d;
        this.m41 = this.e; this.m42 = this.f;
        this.is2D = true;
      }
      multiply(other) {
        const o = other || new globalThis.DOMMatrix();
        return new globalThis.DOMMatrix([
          this.a * o.a + this.c * o.b,
          this.b * o.a + this.d * o.b,
          this.a * o.c + this.c * o.d,
          this.b * o.c + this.d * o.d,
          this.a * o.e + this.c * o.f + this.e,
          this.b * o.e + this.d * o.f + this.f
        ]);
      }
      translate(tx = 0, ty = 0) { return this.multiply(new globalThis.DOMMatrix([1, 0, 0, 1, tx, ty])); }
      scale(sx = 1, sy = sx) { return this.multiply(new globalThis.DOMMatrix([sx, 0, 0, sy, 0, 0])); }
      invertSelf() {
        const det = this.a * this.d - this.b * this.c || 1;
        const a = this.d / det, b = -this.b / det, c = -this.c / det, d = this.a / det;
        const e = (this.c * this.f - this.d * this.e) / det;
        const f = (this.b * this.e - this.a * this.f) / det;
        this.a = this.m11 = a; this.b = this.m12 = b;
        this.c = this.m21 = c; this.d = this.m22 = d;
        this.e = this.m41 = e; this.f = this.m42 = f;
        return this;
      }
    };
  }
  if (typeof globalThis.Path2D === "undefined") {
    globalThis.Path2D = class Path2D {};
  }
  if (typeof globalThis.ImageData === "undefined") {
    globalThis.ImageData = class ImageData {
      constructor(data, width, height) {
        this.data = data; this.width = width; this.height = height;
      }
    };
  }
  const pdfMjsUrl = url.pathToFileURL(path.join(PROJECT_DIR, "node_modules", "pdfjs-dist", "legacy", "build", "pdf.mjs")).href;
  const pdfjs = await import(pdfMjsUrl);
  const doc = await pdfjs.getDocument({
    data: new Uint8Array(buffer),
    useSystemFonts: true,
    disableFontFace: true
  }).promise;

  const pages = [];
  for (let i = 1; i <= doc.numPages; i++) {
    const page = await doc.getPage(i);
    const content = await page.getTextContent();
    let line = "";
    let lastY = null;
    const lines = [];
    for (const item of content.items) {
      if (typeof item.str !== "string") continue;
      const y = item.transform?.[5] ?? null;
      if (lastY !== null && y !== null && Math.abs(y - lastY) > 2.2) {
        if (line.trim()) lines.push(line.trim());
        line = "";
      }
      line += (line && !line.endsWith(" ") && !item.str.startsWith(" ") ? " " : "") + item.str;
      if (item.hasEOL) {
        if (line.trim()) lines.push(line.trim());
        line = "";
      }
      lastY = y;
    }
    if (line.trim()) lines.push(line.trim());
    const cleanLines = lines.map((l) => l.replace(/\s+/g, " ").trim()).filter(Boolean);
    pages.push({
      page: i,
      lines: cleanLines,
      text: cleanLines.join("\n")
    });
  }
  await doc.destroy();
  return pages;
}

// Convert .docx -> temporary .pdf via installed Microsoft Word COM for 100% exact pagination
function convertDocxToPdfViaWord(docxPath, pdfPath) {
  return new Promise((resolve) => {
    const ps = `
      $ErrorActionPreference = 'Stop'
      $w = $null
      try {
        $w = New-Object -ComObject Word.Application
        $w.Visible = $false
        $w.DisplayAlerts = 0
        $doc = $w.Documents.Open('${docxPath.replace(/'/g, "''")}', $false, $true, $false)
        $doc.ExportAsFixedFormat('${pdfPath.replace(/'/g, "''")}', 17)
        $doc.Close(0)
        Write-Output 'OK'
      } catch {
        Write-Output ('ERR:' + $_.Exception.Message)
      } finally {
        if ($w -ne $null) {
          try { $w.Quit(0) } catch {}
          try { [System.Runtime.InteropServices.Marshal]::ReleaseComObject($w) | Out-Null } catch {}
        }
      }
    `;
    child_process.execFile("powershell.exe", ["-NoProfile", "-Command", ps], { timeout: 25000, windowsHide: true }, (err, stdout) => {
      if (err || !String(stdout).includes("OK") || !fs.existsSync(pdfPath)) {
        resolve(false);
      } else {
        resolve(true);
      }
    });
  });
}

// Extract DOCX XML structure: fallback page breaks + ordered embedded images & nearby captions
function inspectDocxXmlAndImages(buffer) {
  try {
    const AdmZip = require("adm-zip");
    const zip = new AdmZip(buffer);
    const docXmlEntry = zip.getEntry("word/document.xml");
    if (!docXmlEntry) return { fallbackPages: [], images: [] };
    const xml = docXmlEntry.getData().toString("utf8");

    // Map relationship IDs -> word/media/...
    const relsMap = {};
    const relsEntry = zip.getEntry("word/_rels/document.xml.rels");
    if (relsEntry) {
      const relsXml = relsEntry.getData().toString("utf8");
      for (const m of relsXml.matchAll(/<Relationship\b[^>]*Id="([^"]+)"[^>]*Target="([^"]+)"/gi)) {
        const id = m[1];
        const target = m[2].replace(/^\/+/, "");
        if (/media\//i.test(target)) {
          relsMap[id] = target.startsWith("word/") ? target : `word/${target.replace(/^\.\.\//, "")}`;
        }
      }
    }

    // Walk paragraphs (<w:p ...>...</w:p>) tracking page breaks and image references
    let curPage = 1;
    const paragraphs = [];
    const pMatches = xml.match(/<w:p[\s>][\s\S]*?<\/w:p>/g) || [];

    for (const pXml of pMatches) {
      const pageBreaks = (pXml.match(/<w:lastRenderedPageBreak\b|<w:br\b[^>]*w:type="page"/g) || []).length;
      if (pageBreaks > 0) curPage += pageBreaks;

      const texts = [];
      for (const tm of pXml.matchAll(/<w:t(?:\s[^>]*)?>([\s\S]*?)<\/w:t>/g)) {
        texts.push(tm[1].replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&apos;/g, "'"));
      }
      const pText = texts.join("").replace(/\s+/g, " ").trim();

      const imgRids = [];
      for (const im of pXml.matchAll(/(?:r:embed|r:id)="([^"]+)"/g)) {
        if (relsMap[im[1]]) imgRids.push(im[1]);
      }

      paragraphs.push({ page: curPage, text: pText, imgRids });
    }

    // Build fallback pages from XML paragraphs
    const pageMap = new Map();
    for (const p of paragraphs) {
      if (!pageMap.has(p.page)) pageMap.set(p.page, []);
      if (p.text) pageMap.get(p.page).push(p.text);
    }
    const fallbackPages = [...pageMap.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([page, lines]) => ({ page, lines, text: lines.join("\n") }));

    // Extract ordered images with nearby captions & anchor text
    const images = [];
    let imgOrder = 0;
    for (let i = 0; i < paragraphs.length; i++) {
      const p = paragraphs[i];
      for (const rid of p.imgRids) {
        const mediaPath = relsMap[rid];
        const entry = zip.getEntry(mediaPath);
        if (!entry) continue;
        const ext = path.extname(mediaPath).toLowerCase();
        if (![".png", ".jpg", ".jpeg", ".webp"].includes(ext)) continue;
        const imgBuf = entry.getData();
        if (imgBuf.length < 2500) continue; // skip tiny icons/bullets

        imgOrder++;
        // Look in nearby paragraphs [i-2 .. i+2] for explicit caption ("Рисунок X", "Малюнок X") and anchor text
        const windowTexts = [];
        for (let k = Math.max(0, i - 2); k <= Math.min(paragraphs.length - 1, i + 2); k++) {
          if (paragraphs[k].text) windowTexts.push(paragraphs[k].text);
        }
        let detectedCaption = null;
        for (const k of [i + 1, i, i + 2, i - 1]) {
          const cand = paragraphs[k]?.text || "";
          const capMatch = cand.match(/(?:Рисунок|Рис\.?|Малюнок|Мал\.?|Скріншот|Зображення|Figure|Fig\.?)\s*[№#]?\s*\d+(?:[.,-]\d+)*[^\n]*/iu);
          if (capMatch) {
            detectedCaption = capMatch[0].slice(0, 110).trim();
            break;
          }
        }

        images.push({
          order: imgOrder,
          xmlPage: p.page,
          mime: ext === ".png" ? "image/png" : "image/jpeg",
          base64: imgBuf.toString("base64"),
          caption: detectedCaption || `Малюнок / Скріншот №${imgOrder}`,
          nearbyText: windowTexts.join(" ").slice(0, 180)
        });
      }
    }

    return { fallbackPages, images };
  } catch (e) {
    console.error("DOCX XML inspect error:", e);
    return { fallbackPages: [], images: [] };
  }
}

// Describe embedded lab screenshots via Gemini Vision in fast batches of 5
async function describeReportScreenshots(images) {
  if (!images.length || !config.scanReportImages) return;
  if (config.provider !== "gemini" || !config.apiKey) return;

  const toScan = images.slice(0, 20); // cap at 20 screenshots for fast import
  const batchSize = 5;
  const modelsToTry = [config.model, "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"].filter((v, i, a) => v && a.indexOf(v) === i);

  for (let start = 0; start < toScan.length; start += batchSize) {
    const batch = toScan.slice(start, start + batchSize);
    const parts = [];
    batch.forEach((img, idx) => {
      parts.push({ text: `IMAGE_${idx + 1} (підпис у звіті: "${img.caption}"):` });
      parts.push({ inline_data: { mime_type: img.mime, data: img.base64 } });
    });
    parts.push({
      text: `Опиши кожне зображення зі звіту лабораторної роботи студента РІВНО одним коротким інформативним рядком українською мовою.
Обов'язково вкажи конкретні команди в терміналі/консолі (напр. tracert, ping, ipconfig, wireshark, код, SQL), IP-адреси, назви вікон або елементи схеми, які видно на скріншоті.
Формат строго по рядках:
IMAGE_1: [що конкретно зображено]
IMAGE_2: [що конкретно зображено]`
    });

    for (const m of modelsToTry) {
      try {
        const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(m)}:generateContent`;
        const res = await fetch(endpoint, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-goog-api-key": config.apiKey
          },
          body: JSON.stringify({
            contents: [{ role: "user", parts }],
            generationConfig: { temperature: 0.1, maxOutputTokens: 600 }
          }),
          signal: AbortSignal.timeout(18000)
        });
        if (!res.ok) continue;
        const j = await res.json();
        const reply = (j.candidates?.[0]?.content?.parts || []).map((p) => p.text || "").join("\n");
        for (let idx = 0; idx < batch.length; idx++) {
          const re = new RegExp(`IMAGE_${idx + 1}\\s*[:—-]\\s*(.+)`, "i");
          const match = reply.match(re);
          if (match && match[1]) {
            batch[idx].visionDesc = match[1].trim();
          }
        }
        break;
      } catch {}
    }
  }
}

function matchImageToPdfPage(img, pages) {
  if (!pages.length) return img.xmlPage || 1;
  // 1. Try matching explicit caption (e.g. "Рисунок 3")
  if (img.caption && !img.caption.startsWith("Малюнок / Скріншот №")) {
    const shortCap = img.caption.slice(0, 32).toLowerCase();
    const found = pages.find((p) => p.text.toLowerCase().includes(shortCap));
    if (found) return found.page;

    const numMatch = img.caption.match(/(?:Рисунок|Рис\.?|Малюнок|Мал\.?)\s*[№#]?\s*(\d+(?:[.,-]\d+)?)/iu);
    if (numMatch) {
      const figNumRe = new RegExp(`(?:Рисунок|Рис\\.?|Малюнок|Мал\\.?)\\s*[№#]?\\s*${numMatch[1].replace(".", "\\.")}(?!\\d)`, "iu");
      const byNum = pages.find((p) => figNumRe.test(p.text));
      if (byNum) return byNum.page;
    }
  }
  // 2. Match by nearby paragraph words overlap
  if (img.nearbyText) {
    const words = (img.nearbyText.toLowerCase().match(/[\p{L}\p{N}]{4,}/gu) || []).slice(0, 12);
    if (words.length) {
      let bestPage = null;
      let bestHits = 0;
      for (const p of pages) {
        const pLow = p.text.toLowerCase();
        let hits = 0;
        for (const w of words) if (pLow.includes(w)) hits++;
        if (hits > bestHits) {
          bestHits = hits;
          bestPage = p.page;
        }
      }
      if (bestPage && bestHits >= 2) return bestPage;
    }
  }
  return Math.min(pages.length, Math.max(1, img.xmlPage || 1));
}

async function indexStructuredDocument(fileName, buffer, filePathHint = null, docRole = "report") {
  const ext = path.extname(fileName).toLowerCase();
  const isTheory = docRole === "theory";

  // Plain text / code / markdown files
  if ([".txt", ".md", ".markdown", ".csv", ".json", ".py", ".js", ".ts", ".html", ".xml"].includes(ext)) {
    const raw = buffer.toString("utf8").replace(/^\uFEFF/, "");
    const chunks = chunkPlainText(raw, fileName).map((c) => ({ ...c, docRole }));
    return { chunks, reportMap: null, pagesCount: null, imagesCount: 0, images: [] };
  }

  let pages = [];
  let docxImages = [];

  if (ext === ".pdf") {
    pages = await parsePdfBufferToPages(buffer);
  } else if (ext === ".docx") {
    const { fallbackPages, images } = inspectDocxXmlAndImages(buffer);
    docxImages = isTheory ? [] : images; // fast text import for huge lectures/manuals

    if (!isTheory) {
      // Convert via Word COM to temporary PDF for 100% accurate page numbers on lab reports!
      const tmpId = crypto.randomUUID().slice(0, 8);
      const tmpDocx = filePathHint && fs.existsSync(filePathHint)
        ? filePathHint
        : path.join(os.tmpdir(), `sufler-doc-${tmpId}.docx`);
      const createdTmpDocx = tmpDocx !== filePathHint;
      const tmpPdf = path.join(os.tmpdir(), `sufler-doc-${tmpId}.pdf`);

      try {
        if (createdTmpDocx) fs.writeFileSync(tmpDocx, buffer);
        const converted = await convertDocxToPdfViaWord(tmpDocx, tmpPdf);
        if (converted && fs.existsSync(tmpPdf)) {
          pages = await parsePdfBufferToPages(fs.readFileSync(tmpPdf));
        }
      } catch (e) {
        console.warn("Word PDF conversion fallback:", e);
      } finally {
        if (createdTmpDocx) try { fs.rmSync(tmpDocx, { force: true }); } catch {}
        try { fs.rmSync(tmpPdf, { force: true }); } catch {}
      }
    }

    if (!pages.length) {
      pages = fallbackPages;
      if (!pages.length) {
        const mammoth = require("mammoth");
        const raw = (await mammoth.extractRawText({ buffer })).value || "";
        pages = [{ page: 1, lines: raw.split("\n").map((l) => l.trim()).filter(Boolean), text: raw }];
      }
    }

    // Run fast Gemini Vision OCR/description on embedded lab report screenshots
    if (!isTheory && docxImages.length) {
      await describeReportScreenshots(docxImages);
      for (const img of docxImages) {
        img.matchedPage = matchImageToPdfPage(img, pages);
      }
    }
  } else {
    throw new Error(`Формат ${ext || "файлу"} не підтримується (використовуйте .docx, .pdf, .txt, .md)`);
  }

  // Build structured page chunks & (for reports) full page-by-page Report Map!
  const chunks = [];
  const mapLines = [`📑 Карта звіту «${fileName}» (усього сторінок: ${pages.length}):`];
  let currentHeading = "";

  for (const p of pages) {
    const pageFigures = [];
    const pageHeadings = [];

    for (const line of p.lines) {
      if (line.length <= 90 && HEADING_LINE_RE.test(line) && !/[?]$/.test(line)) {
        const cleanH = line.replace(/^#+\s*/, "").replace(/:$/, "").trim();
        currentHeading = cleanH;
        if (!pageHeadings.includes(cleanH)) pageHeadings.push(cleanH);
      }
      for (const m of line.matchAll(CAPTION_LINE_RE)) {
        const cap = m[1].trim().slice(0, 100);
        if (!pageFigures.some((f) => f.toLowerCase() === cap.toLowerCase())) {
          pageFigures.push(cap);
        }
      }
    }

    const imgsOnPage = docxImages.filter((img) => img.matchedPage === p.page);
    const imgNotes = [];
    for (const img of imgsOnPage) {
      if (!pageFigures.some((f) => f.toLowerCase().includes(img.caption.slice(0, 14).toLowerCase()))) {
        pageFigures.push(img.caption);
      }
      if (img.visionDesc) {
        imgNotes.push(`[Скріншот ${img.caption}: ${img.visionDesc}]`);
      } else {
        imgNotes.push(`[Вбудоване зображення: ${img.caption}]`);
      }
    }

    const topicPreview = pageHeadings.length
      ? pageHeadings.join(" / ")
      : (p.lines[0] || "Порожня/графічна сторінка").slice(0, 85);

    if (!isTheory) {
      let mapEntry = `• Стор. ${p.page}: ${topicPreview}`;
      if (pageFigures.length) mapEntry += ` | Ілюстрації/Таблиці: ${pageFigures.join("; ")}`;
      if (imgNotes.length) mapEntry += ` | Візуально: ${imgNotes.join(" ")}`;
      mapLines.push(mapEntry);
    }

    const enrichedPageText = [p.text, ...imgNotes].filter(Boolean).join("\n");
    if (!enrichedPageText.trim()) continue;

    const pieces = splitPageIntoPieces(enrichedPageText, isTheory ? 1050 : 950);
    pieces.forEach((pieceText, idx) => {
      const secParts = [fileName, `Сторінка ${p.page}`];
      if (currentHeading) secParts.push(currentHeading);
      if (!isTheory && pageFigures.length) secParts.push(pageFigures.slice(0, 2).join(", "));

      const prefixLabel = isTheory ? "Методичка/Лекція" : "Звіт";
      const metaHeader = `[${prefixLabel}: ${fileName} | Сторінка ${p.page}${currentHeading ? ` | Розділ: ${currentHeading}` : ""}${!isTheory && pageFigures.length ? ` | Рисунки/Таблиці на сторінці: ${pageFigures.join("; ")}` : ""}]`;
      chunks.push({
        id: crypto.randomUUID(),
        docName: fileName,
        docRole,
        page: p.page,
        figures: pageFigures,
        section: secParts.join(" · ") + (pieces.length > 1 ? ` (ч.${idx + 1})` : ""),
        text: `${metaHeader}\n${pieceText}`
      });
    });
  }

  return {
    chunks,
    reportMap: isTheory ? null : mapLines.join("\n"),
    pagesCount: pages.length,
    imagesCount: docxImages.length,
    images: isTheory ? [] : saveReportImages(fileName, docxImages)
  };
}

// Persist screenshots from the report to disk so they can be previewed inside answers
function saveReportImages(docName, images) {
  const dir = reportImagesDir(docName);
  try { fs.rmSync(dir, { recursive: true, force: true }); } catch {}
  if (!images || !images.length) return [];
  fs.mkdirSync(dir, { recursive: true });
  const meta = [];
  for (const img of images) {
    try {
      const ext = img.mime === "image/png" ? "png" : "jpg";
      const file = `${img.order}.${ext}`;
      fs.writeFileSync(path.join(dir, file), Buffer.from(img.base64, "base64"));
      meta.push({
        order: img.order,
        page: img.matchedPage || img.xmlPage || null,
        caption: img.caption,
        auto: String(img.caption || "").startsWith("Малюнок / Скріншот"),
        desc: img.visionDesc || "",
        file
      });
    } catch (e) {
      console.warn("save report image failed:", e);
    }
  }
  return meta;
}

function splitPageIntoPieces(text, maxChars = 950) {
  const lines = text.split("\n");
  const out = [];
  let buf = [];
  let len = 0;
  for (const line of lines) {
    if (len + line.length > maxChars && buf.length) {
      out.push(buf.join("\n").trim());
      buf = [];
      len = 0;
    }
    buf.push(line);
    len += line.length + 1;
  }
  if (buf.length && buf.join("\n").trim()) {
    out.push(buf.join("\n").trim());
  }
  return out;
}

function chunkPlainText(rawText, docName, maxChars = 850) {
  const text = (rawText || "").replace(/\r/g, "").trim();
  if (!text) return [];
  const out = [];
  let section = docName;
  let buf = [];

  const flush = () => {
    const t = buf.join("\n").trim();
    if (t) {
      out.push({
        id: crypto.randomUUID(),
        docName,
        section,
        text: t
      });
    }
    buf = [];
  };

  for (const lineRaw of text.split("\n")) {
    const line = lineRaw.trim();
    if (!line) {
      if (buf.join("\n").length > maxChars * 0.5) flush();
      continue;
    }
    if (line.length <= 65 && /^(#{1,6}\s+.+|[A-ZА-ЯІЇЄҐ][A-ZА-ЯІЇЄҐ0-9 /,-]{2,55}:?)$/u.test(line) && !/[.!?]$/.test(line)) {
      flush();
      section = `${docName} · ${line.replace(/^#+\s*/, "").replace(/:$/, "")}`;
      continue;
    }
    if (buf.join("\n").length + line.length > maxChars) flush();
    if (line.length > maxChars) {
      for (let i = 0; i < line.length; i += maxChars) {
        buf.push(line.slice(i, i + maxChars));
        flush();
      }
      continue;
    }
    buf.push(line);
  }
  flush();
  return out;
}

// Automatically extract technical terms, commands, and identifiers from uploaded lab report for Whisper ASR!
function extractAutoTermsFromChunks(chunks) {
  const full = (chunks || []).map((c) => c.text || "").join("\n");
  if (!full) return [];
  const counts = new Map();
  // Match Latin technical words/identifiers/commands (tracert, Wireshark, ICMP, calc_crc, VLAN, etc.)
  const latinMatches = full.match(/\b[A-Za-z][A-Za-z0-9_+#.-]{2,24}\b/g) || [];
  const stopLatin = new Set(["the", "and", "for", "with", "from", "that", "this", "true", "false", "null", "void", "main", "return", "print", "image", "page", "http", "https", "www", "com", "org", "net"]);
  for (const w of latinMatches) {
    const clean = w.replace(/[.-]+$/, "");
    if (clean.length < 3 || stopLatin.has(clean.toLowerCase())) continue;
    counts.set(clean, (counts.get(clean) || 0) + 1);
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 32)
    .map((e) => e[0]);
}

// ============================================================================
// Subject Folders (Папки дисциплін: Звіти + Лекції та Методички)
// ============================================================================
const SUBJECTS_ROOT_DIR = path.join(os.homedir(), "Documents", "AI-Sufler-Subjects");
const SUPPORTED_DOC_EXTS = new Set([".docx", ".pdf", ".txt", ".md", ".markdown"]);

function safeFolderSlug(name) {
  const cleaned = String(name || "Дисципліна")
    .replace(/[<>:"/\\|?*\x00-\x1F]/g, "")
    .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 60);
  return cleaned || "Дисципліна";
}

function ensureSubjectFolderStructure(prof) {
  if (!prof.folderPath) {
    prof.folderPath = path.join(SUBJECTS_ROOT_DIR, safeFolderSlug(prof.name));
  }
  const reportsDir = path.join(prof.folderPath, "Звіти");
  const theoryDir = path.join(prof.folderPath, "Лекції та Методички");
  fs.mkdirSync(reportsDir, { recursive: true });
  fs.mkdirSync(theoryDir, { recursive: true });
  return { root: prof.folderPath, reportsDir, theoryDir };
}

function guessDocRoleFromPath(relPath, fileName) {
  const relLow = relPath.toLowerCase();
  const fnLow = fileName.toLowerCase();
  if (/(лекц|метод|теор|конспект|підруч|посібник|manual|lecture|theory)/iu.test(relLow)) return "theory";
  if (/(звіт|лаб|report|lab|lr)/iu.test(relLow)) return "report";
  if (/(лекц|метод|теор|підруч|manual|lecture|lec)/iu.test(fnLow)) return "theory";
  return "report";
}

function collectFolderDocs(rootDir) {
  const found = [];
  if (!rootDir || !fs.existsSync(rootDir)) return found;
  const walk = (dir, depth) => {
    if (depth > 2) return;
    let entries = [];
    try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const ent of entries) {
      if (ent.name.startsWith("~$") || ent.name.startsWith(".")) continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        walk(full, depth + 1);
      } else if (ent.isFile()) {
        const ext = path.extname(ent.name).toLowerCase();
        if (!SUPPORTED_DOC_EXTS.has(ext)) continue;
        try {
          const st = fs.statSync(full);
          const rel = path.relative(rootDir, full);
          found.push({
            fullPath: full,
            relPath: rel,
            name: ent.name,
            mtimeMs: Math.round(st.mtimeMs),
            docRole: guessDocRoleFromPath(path.dirname(rel), ent.name)
          });
        } catch {}
      }
    }
  };
  walk(rootDir, 0);
  return found;
}

async function syncProfileFolder(prof) {
  if (!prof.folderPath || !fs.existsSync(prof.folderPath)) {
    throw new Error("Папку дисципліни не знайдено — спочатку створіть або оберіть папку");
  }
  if (!prof.reportMaps) prof.reportMaps = {};
  if (!prof.reportImages) prof.reportImages = {};
  if (!prof.folderMeta) prof.folderMeta = {};

  const files = collectFolderDocs(prof.folderPath);
  const currentNames = new Set(files.map((f) => f.name));
  const addedOrUpdated = [];
  const removed = [];

  // Remove files that were previously synced from folder and deleted on disk
  for (const prevName of Object.keys(prof.folderMeta)) {
    if (!currentNames.has(prevName)) {
      prof.chunks = (prof.chunks || []).filter((c) => c.docName !== prevName);
      delete prof.reportMaps[prevName];
      delete prof.reportImages[prevName];
      removeReportImages(prevName);
      delete prof.folderMeta[prevName];
      removed.push(prevName);
    }
  }

  // Index only new or modified files (fast incremental sync!)
  for (const f of files) {
    const prev = prof.folderMeta[f.name];
    if (prev && prev.mtimeMs === f.mtimeMs && prev.docRole === f.docRole) {
      continue;
    }
    try {
      const buf = fs.readFileSync(f.fullPath);
      const { chunks: newChunks, reportMap, pagesCount, imagesCount, images: reportImgs } = await indexStructuredDocument(f.name, buf, f.fullPath, f.docRole);
      if (newChunks.length) {
        prof.chunks = [...newChunks, ...(prof.chunks || []).filter((c) => c.docName !== f.name)];
        if (reportMap) prof.reportMaps[f.name] = reportMap;
        else delete prof.reportMaps[f.name];
        if (f.docRole === "report") prof.reportImages[f.name] = reportImgs || [];
        else delete prof.reportImages[f.name];
        prof.folderMeta[f.name] = { mtimeMs: f.mtimeMs, docRole: f.docRole, relPath: f.relPath };
        addedOrUpdated.push({ name: f.name, role: f.docRole, pages: pagesCount, images: imagesCount });
      }
    } catch (e) {
      console.warn(`Sync skip ${f.name}:`, e.message);
    }
  }

  // Auto-select latest report as activeReportDoc if none selected or previous was deleted
  const reportNames = [...new Set((prof.chunks || []).filter((c) => (c.docRole || "report") === "report").map((c) => c.docName))];
  if (prof.activeReportDoc && !reportNames.includes(prof.activeReportDoc)) {
    prof.activeReportDoc = reportNames[0] || null;
  } else if (!prof.activeReportDoc && reportNames.length) {
    prof.activeReportDoc = reportNames[0];
  }

  prof.autoVocabulary = extractAutoTermsFromChunks(prof.chunks);
  saveProfiles();
  broadcastState();

  if (addedOrUpdated.some((x) => x.role === "report")) {
    generateDefensePackForProfile(prof).catch((e) => console.warn("Auto defense pack skipped:", e));
  }
  return { totalFiles: files.length, addedOrUpdated, removed };
}

// Build smart context:
// - Full mode (deep / defense pack / short reports <= 6.5k chars): full active report + map + lectures
// - Turbo mode (live quick answers): always full page/figure map + report passport + top relevant chunks (4-5x fewer tokens -> 25-40% faster first token!)
function buildReportKnowledgeContext(prof, question, opts = {}) {
  const allChunks = prof?.chunks || [];
  const reportMapsObj = prof?.reportMaps || {};
  const fullMode = !!opts.fullMode;

  const reportChunks = allChunks.filter((c) => (c.docRole || "report") === "report");
  const theoryChunks = allChunks.filter((c) => c.docRole === "theory");

  if (!reportChunks.length && !theoryChunks.length) {
    return { knowledgeBlock: "", hasReportPages: false };
  }

  // Focus on the selected active lab report (or all reports if activeReportDoc === "__all__" / null)
  const activeDoc = prof?.activeReportDoc && prof.activeReportDoc !== "__all__" ? prof.activeReportDoc : null;
  const scopedReportChunks = activeDoc
    ? reportChunks.filter((c) => c.docName === activeDoc)
    : reportChunks;
  const finalReportChunks = scopedReportChunks.length ? scopedReportChunks : reportChunks;

  // Report map ONLY for the active lab report (always included so page & figure numbers are 100% accurate!)
  let mapsText = "";
  if (activeDoc && reportMapsObj[activeDoc]) {
    mapsText = reportMapsObj[activeDoc].slice(0, 4800);
  } else {
    mapsText = Object.values(reportMapsObj).filter(Boolean).join("\n\n").slice(0, 4800);
  }

  // Group report chunks by docName
  const byDoc = new Map();
  for (const c of finalReportChunks) {
    const dn = c.docName || "Звіт";
    if (!byDoc.has(dn)) byDoc.set(dn, []);
    byDoc.get(dn).push(c);
  }

  const totalReportChars = finalReportChunks.reduce((sum, c) => sum + (c.text?.length || 0), 0);
  const useFullReport = fullMode || totalReportChars <= 6500;

  let block = "";
  if (mapsText) {
    block += `\n\n<report_map>\nПОВНА КАРТА МОГО АКТИВНОГО ЗВІТУ ПО СТОРІНКАХ І РИСУНКАХ:\n${mapsText}\n</report_map>`;
  }

  if (useFullReport) {
    const fullDocBlocks = [];
    let usedFullChars = 0;
    const largeReportNames = new Set();
    for (const [dn, dChunks] of byDoc.entries()) {
      const joined = dChunks.map((c) => c.text).join("\n\n");
      if (joined.length <= 36000 && usedFullChars + joined.length <= 42000) {
        fullDocBlocks.push(`=== ПОВНИЙ ТЕКСТ АКТИВНОГО ЗВІТУ «${dn}» ===\n${joined}`);
        usedFullChars += joined.length;
      } else {
        largeReportNames.add(dn);
      }
    }
    if (fullDocBlocks.length) {
      block += `\n\n<full_lab_report>\n${fullDocBlocks.join("\n\n")}\n</full_lab_report>`;
    }
    if (largeReportNames.size > 0) {
      const relevantRep = searchKnowledgeInList(finalReportChunks, question, 6);
      if (relevantRep.length) {
        block += `\n\n<report_details>\nФРАГМЕНТИ ЗВІТУ:\n${relevantRep.map((c) => `--- ${c.section || c.docName} ---\n${c.text}`).join("\n\n")}\n</report_details>`;
      }
    }
  } else {
    // Turbo mode: short passport (topic/variant/goal) + explicit page/figure hits + top 4 relevant report chunks
    const picked = [];
    const seenIds = new Set();
    const addChunk = (c) => {
      if (!c) return;
      const key = c.id || `${c.docName}:${c.page}:${(c.text || "").slice(0, 40)}`;
      if (seenIds.has(key)) return;
      seenIds.add(key);
      picked.push(c);
    };

    // 1) Passport from first chunk of active report (topic, goal, variant)
    const firstChunk = finalReportChunks[0];
    if (firstChunk) {
      addChunk({ ...firstChunk, text: (firstChunk.text || "").slice(0, 950) });
    }

    // 2) If question explicitly mentions a page or figure number, include that exact page chunk!
    const qPageM = String(question || "").match(/(?:сторін\w*|стор\.?|page)\s*(\d+)/iu);
    const qFigM = String(question || "").match(/(?:рисун\w*|малюн\w*|рис\.?|мал\.?|скрін\w*)\s*[№#]?\s*(\d+)/iu);
    if (qPageM) {
      const pg = Number(qPageM[1]);
      for (const c of finalReportChunks) {
        if (c.page === pg) addChunk(c);
      }
    }
    if (qFigM) {
      const fn = qFigM[1];
      const figRe = new RegExp(`(?:рисун\\w*|малюн\\w*|рис\\.?|мал\\.?)\\s*[№#]?\\s*${fn}\\b`, "iu");
      for (const c of finalReportChunks) {
        if (figRe.test(c.text || "")) addChunk(c);
      }
    }

    // 3) Top 4 most relevant report chunks by keyword score
    const topRep = searchKnowledgeInList(finalReportChunks, question, 4);
    for (const c of topRep) {
      if (picked.length >= 6) break;
      addChunk(c);
    }

    if (picked.length) {
      block += `\n\n<full_lab_report>\nНАЙРЕЛЕВАНТНІШІ ФРАГМЕНТИ МОГО АКТИВНОГО ЗВІТУ:\n${picked.map((c) => `--- ${c.section || c.docName}${c.page ? ` (стор. ${c.page})` : ""} ---\n${c.text}`).join("\n\n")}\n</full_lab_report>`;
    }
  }

  // Add relevant excerpts from Lectures & Lab Manuals (top 3 in turbo mode, 6 in full mode)
  if (theoryChunks.length) {
    const relevantTheory = searchKnowledgeInList(theoryChunks, question, fullMode ? 6 : 3);
    if (relevantTheory.length) {
      block += `\n\n<lectures_and_manuals>\nТЕОРІЯ З МЕТОДИЧОК ТА ЛЕКЦІЙ ЦІЄЇ ДИСЦИПЛІНИ (використовуй ці точні визначення, формули й вимоги викладача):\n${relevantTheory.map((c) => `--- ${c.section || c.docName} ---\n${c.text}`).join("\n\n")}\n</lectures_and_manuals>`;
    }
  }

  const hasReportPages = !!mapsText || finalReportChunks.some((c) => c.page != null);
  return { knowledgeBlock: block, hasReportPages };
}

// Generate Complete "Zero-Study" Lab Defense Pack (35-sec Opening Speech + Control Questions + Tricky Teacher Questions)
async function generateDefensePackForProfile(prof) {
  const chunks = prof?.chunks || [];
  if (!chunks.length) throw new Error("Спочатку завантажте файл звіту (.docx або .pdf) у цей профіль!");

  const { knowledgeBlock } = buildReportKnowledgeContext(prof, "мета завдання хід роботи висновки контрольні питання варіант", { fullMode: true });
  const systemPrompt = `Ти — досвідчений помічник студента для швидкої здачі та захисту лабораторної роботи без попереднього зубріння.
Проаналізуй завантажений звіт студента і підготуй повний пакет для захисту українською мовою. Пиши живою, природною мовою студента (від першої особи: «У цій роботі я...», без канцеляризмів і без «води»), з ТОЧНИМИ посиланнями на сторінки та рисунки/таблиці зі звіту!`;

  const userPrompt = `На основі мого звіту нижче створи 2 частини, розділені точним маркером ===ШПАРГАЛКА===:

Частина 1 (до маркера ===ШПАРГАЛКА===):
Напиши готову **🎤 Вступну промову для початку захисту (на 35–45 секунд читання вголос)**, коли викладач каже «Показуйте звіт, розказуйте що робили».
Формат Частини 1:
📍 Відкривай по ходу розповіді: [перелічи ключові сторінки й рисунки звіту]
Далі 4–6 природних речень від першої особи: яка тема/мета і мій варіант (якщо вказаний), що конкретно я виконав по кроках (із згадкою сторінок, команд/коду та номерів рисунків, напр. «на 4-й сторінці, рисунок 1, я налаштував... а на 7-й сторінці, рисунок 3 — перевірив трасування...»), і який головний результат/висновок отримав.

===ШПАРГАЛКА===

Частина 2 (після маркера ===ШПАРГАЛКА===):
1. **📋 Контрольні питання зі звіту** (якщо у звіті є розділ контрольних питань — дай короткі й чіткі відповіді на КОЖНЕ з них; якщо їх немає у файлі — пропусти цей пункт).
2. **🔥 Топ-6 питань, які викладач спитає САМЕ ПО МОЄМУ ЗВІТУ** (чому вийшли саме такі цифри/результати на моїх скріншотах, що означають використані мною команди/прапорці/рядки коду, де слабкі місця) — кожне питання + коротка готова відповідь у 1–2 речення з вказівкою сторінки/рисунка!
3. **💡 Головна суть лаби на пальцях (у 3 реченнях)** — щоб я за 10 секунд сам зрозумів, про що ця робота.
${knowledgeBlock}`;

  const primaryCfg = {
    provider: config.provider,
    apiKey: config.apiKey,
    model: config.model,
    customBaseUrl: config.customBaseUrl
  };

  let full = "";
  try {
    await streamFromSingleProvider(
      primaryCfg,
      { systemPrompt, userPrompt, imageBase64: null, maxTokens: 2200 },
      { onFirstToken: () => {}, onChunk: (c) => { full += c; } },
      AbortSignal.timeout(35000)
    );
  } catch (e) {
    if (canUseFallback()) {
      full = "";
      await streamFromSingleProvider(
        config.fallback,
        { systemPrompt, userPrompt, imageBase64: null, maxTokens: 2200 },
        { onFirstToken: () => {}, onChunk: (c) => { full += c; } },
        AbortSignal.timeout(35000)
      );
    } else {
      throw e;
    }
  }

  const parts = full.split("===ШПАРГАЛКА===");
  const introSpeech = (parts[0] || full).trim();
  const cheatSheet = (parts[1] || "").trim();

  prof.defensePack = {
    generatedAt: Date.now(),
    introSpeech,
    cheatSheet
  };
  saveProfiles();
  broadcastState();
  return prof.defensePack;
}

// ============================================================================
// Auto-Saved Call Sessions & Export
// ============================================================================
let currentSession = null;

function startNewSessionRecord() {
  const now = Date.now();
  const prof = getActiveProfile();
  currentSession = {
    id: `session-${now}-${crypto.randomUUID().slice(0, 6)}`,
    startedAt: now,
    updatedAt: now,
    profileName: prof?.name || "Основний",
    title: `${new Date(now).toLocaleString("uk-UA", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })} · ${prof?.name || "Сесія"}`,
    items: [], // { id, time, question, answer, model, kind }
    transcript: [] // { time, source, text }
  };
}

function persistCurrentSession() {
  if (!currentSession) return;
  if (!currentSession.items.length && !currentSession.transcript.length) return;
  currentSession.updatedAt = Date.now();
  const filePath = path.join(SESSIONS_DIR, `${currentSession.id}.json`);
  try {
    fs.writeFileSync(filePath, JSON.stringify(currentSession, null, 2), "utf8");
  } catch (e) {
    console.error("Failed to save session:", e);
  }
}

function listSavedSessions() {
  try {
    const files = fs.readdirSync(SESSIONS_DIR).filter((f) => f.endsWith(".json"));
    const list = [];
    for (const f of files) {
      try {
        const j = JSON.parse(fs.readFileSync(path.join(SESSIONS_DIR, f), "utf8"));
        list.push({
          id: j.id,
          title: j.title,
          startedAt: j.startedAt,
          updatedAt: j.updatedAt,
          profileName: j.profileName,
          questionsCount: (j.items || []).length,
          transcriptCount: (j.transcript || []).length
        });
      } catch {}
    }
    return list.sort((a, b) => (b.startedAt || 0) - (a.startedAt || 0));
  } catch {
    return [];
  }
}

function getSavedSession(id) {
  if (currentSession && id === currentSession.id) return currentSession;
  const p = path.join(SESSIONS_DIR, `${path.basename(id)}.json`);
  if (!fs.existsSync(p)) return null;
  try {
    return JSON.parse(fs.readFileSync(p, "utf8"));
  } catch {
    return null;
  }
}

function formatSessionForExport(sess, fmt = "md") {
  if (!sess) return "";
  const lines = [];
  if (fmt === "md") {
    lines.push(`# ${sess.title || "Конспект зустрічі AI Sufler"}`);
    lines.push(`- **Дата:** ${new Date(sess.startedAt).toLocaleString("uk-UA")}`);
    lines.push(`- **Профіль:** ${sess.profileName || "—"}`);
    lines.push(`- **Питань розібрано:** ${(sess.items || []).length}`);
    lines.push("", "---", "", "## 💡 Питання та відповіді ШІ", "");
    for (const it of sess.items || []) {
      lines.push(`### ❓ [${it.time}] ${it.question}`);
      if (it.model) lines.push(`*Модель: ${it.model}*`);
      lines.push("", it.answer, "", "---", "");
    }
    if ((sess.transcript || []).length) {
      lines.push("## 🎙️ Повний транскрипт розмови", "");
      for (const s of sess.transcript) {
        const who = s.source === "remote" ? "🔊 Співрозмовник" : "🎤 Ви";
        lines.push(`- \`[${s.time}]\` **${who}:** ${s.text}`);
      }
    }
  } else {
    lines.push(`${sess.title || "Конспект зустрічі AI Sufler"}`);
    lines.push(`Дата: ${new Date(sess.startedAt).toLocaleString("uk-UA")}`);
    lines.push("====================================================", "");
    for (const it of sess.items || []) {
      lines.push(`[${it.time}] ПИТАННЯ: ${it.question}`);
      lines.push(`ВІДПОВІДЬ (${it.model || "AI"}):\n${it.answer}`);
      lines.push("----------------------------------------------------", "");
    }
    if ((sess.transcript || []).length) {
      lines.push("ТРАНСКРИПТ РОЗМОВИ:", "");
      for (const s of sess.transcript) {
        const who = s.source === "remote" ? "Співрозмовник" : "Ви";
        lines.push(`[${s.time}] ${who}: ${s.text}`);
      }
    }
  }
  return lines.join("\n");
}

// ============================================================================
// Whisper Local CUDA/CPU Engine (Pipe-deadlock immune + Self-healing)
// ============================================================================
function findFileRecursive(dir, filename) {
  if (!fs.existsSync(dir)) return null;
  for (const entry of fs.readdirSync(dir)) {
    const p = path.join(dir, entry);
    if (entry.toLowerCase() === filename.toLowerCase()) return p;
    try {
      if (fs.statSync(p).isDirectory()) {
        const found = findFileRecursive(p, filename);
        if (found) return found;
      }
    } catch {}
  }
  return null;
}

function resolveWhisperPaths() {
  const cudaServer = findFileRecursive(path.join(COPILOT_ASR_DIR, "cuda"), "whisper-server.exe");
  const cpuServer = findFileRecursive(path.join(COPILOT_ASR_DIR, "cpu"), "whisper-server.exe");
  const serverPath = cudaServer || cpuServer;

  const modelsDir = path.join(COPILOT_ASR_DIR, "models");
  let modelPath = null;
  if (fs.existsSync(modelsDir)) {
    const files = fs.readdirSync(modelsDir).filter((f) => f.endsWith(".bin"));
    const turbo = files.find((f) => f.includes("turbo"));
    const small = files.find((f) => f.includes("small"));
    const chosen = turbo || small || files[0];
    if (chosen) modelPath = path.join(modelsDir, chosen);
  }
  return {
    serverPath,
    modelPath,
    backend: cudaServer ? "CUDA (GPU)" : cpuServer ? "CPU" : "Не знайдено"
  };
}

function encodeWav(pcm, sampleRate = 16000) {
  const data = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  const h = Buffer.alloc(44);
  h.write("RIFF", 0);
  h.writeUInt32LE(36 + data.length, 4);
  h.write("WAVE", 8);
  h.write("fmt ", 12);
  h.writeUInt32LE(16, 16);
  h.writeUInt16LE(1, 20);
  h.writeUInt16LE(1, 22);
  h.writeUInt32LE(sampleRate, 24);
  h.writeUInt32LE(sampleRate * 2, 28);
  h.writeUInt16LE(2, 32);
  h.writeUInt16LE(16, 34);
  h.write("data", 36);
  h.writeUInt32LE(data.length, 40);
  return Buffer.concat([h, data]);
}

async function freePort() {
  return new Promise((resolve, reject) => {
    const s = net.createServer();
    s.unref();
    s.on("error", reject);
    s.listen(0, "127.0.0.1", () => {
      const port = s.address().port;
      s.close(() => resolve(port));
    });
  });
}

const HALLUCINATIONS = [
  /^(продолжение следует|субтитры (сделал|создавал|делал)|редактор субтитров|спасибо за просмотр|подписывайтесь)/i,
  /^(thank you( so much)? for watching|thanks for watching|please subscribe|subtitles by)/i,
  /^(дякую за перегляд|субтитри|підписуйтесь)/i,
  /^[.\s…♪\-]*$/
];
const TAG_RE = /[[({（【][^\])}）】]*[\])}）】]|\*[^*]+\*|[♪♫🎶🎵]+/gu;

function cleanTranscript(text) {
  if (!text) return "";
  const stripped = text.replace(TAG_RE, " ").replace(/\s+/g, " ").trim();
  const t = stripped.replace(/^[\s.,!-]+/, "");
  if (!t) return "";
  if (HALLUCINATIONS.some((r) => r.test(t))) return "";
  return stripped;
}

// ---------------------------------------------------------------------------
// Cloud ASR (Groq whisper-large-v3-turbo) with automatic local fallback
// ---------------------------------------------------------------------------
let groqAsrCooldownUntil = 0;

function getGroqKey() {
  const cands = [config.apiKey, config.fallback?.apiKey].map(sanitizeApiKey);
  return cands.find((k) => k.startsWith("gsk_")) || "";
}

function cloudAsrAvailable() {
  return config.asrEngine !== "local" && !!getGroqKey() && Date.now() > groqAsrCooldownUntil;
}

async function transcribeViaGroq(pcm) {
  const key = getGroqKey();
  const prof = getActiveProfile();
  const baseVocab = prof?.vocabulary?.length ? prof.vocabulary : config.vocabulary;
  const merged = [...new Set([...(baseVocab || []), ...(prof?.autoVocabulary || [])])].slice(0, 40).join(", ").slice(0, 380);
  const wavBytes = new Uint8Array(encodeWav(pcm));

  let res = null;
  for (const asrModel of ["whisper-large-v3-turbo", "whisper-large-v3"]) {
    const form = new FormData();
    form.append("file", new Blob([wavBytes], { type: "audio/wav" }), "audio.wav");
    form.append("model", asrModel);
    form.append("language", config.language || "uk");
    form.append("response_format", "verbose_json");
    form.append("temperature", "0");
    if (merged) form.append("prompt", merged);

    res = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {
      method: "POST",
      headers: { authorization: `Bearer ${key}` },
      body: form,
      signal: AbortSignal.timeout(9000)
    });
    if (res.status !== 404) break;
  }
  if (res.status === 429) {
    const ra = Number(res.headers.get("retry-after")) || 20;
    groqAsrCooldownUntil = Date.now() + Math.min(120, ra) * 1000;
    throw new Error("Groq ASR: ліміт запитів (429)");
  }
  if (!res.ok) {
    if (res.status === 401 || res.status === 403) groqAsrCooldownUntil = Date.now() + 10 * 60 * 1000;
    throw new Error(`Groq ASR HTTP ${res.status}`);
  }
  const j = await res.json();
  const segs = j.segments || [];
  const noSpeech = segs.length ? Math.min(...segs.map((s) => s.no_speech_prob ?? 0)) : 0;
  const avgLogprob = segs.length ? segs.reduce((n, s) => n + (s.avg_logprob ?? 0), 0) / segs.length : 0;
  if (noSpeech > 0.65 && avgLogprob < -1.0) return "";
  return j.text || "";
}

class WhisperEngine {
  constructor(onStatus) {
    this.onStatus = onStatus;
    this.proc = null;
    this.port = 0;
    this.starting = null;
    this.queue = [];
    this.busy = false;
    this.backendLabel = "GPU";
  }

  get running() {
    return !!this.proc && this.proc.exitCode === null;
  }

  async ensure() {
    if (this.running) return true;
    if (this.starting) return this.starting;

    this.starting = (async () => {
      const { serverPath, modelPath, backend } = resolveWhisperPaths();
      this.backendLabel = backend;
      if (!serverPath || !modelPath) {
        this.onStatus({ state: "error", label: "Whisper не знайдено в AppData\\Roaming\\copilot\\asr" });
        this.starting = null;
        return false;
      }

      this.onStatus({ state: "busy", label: `Запуск Whisper (${backend})...` });
      this.port = await freePort();
      const args = ["-m", modelPath, "--host", "127.0.0.1", "--port", String(this.port), "-t", "6"];

      const proc = child_process.spawn(serverPath, args, {
        cwd: path.dirname(serverPath),
        windowsHide: true,
        stdio: ["ignore", "ignore", "ignore"]
      });
      this.proc = proc;

      proc.on("exit", (code) => {
        if (this.proc === proc) {
          this.proc = null;
          this.onStatus({ state: "warn", label: `Whisper зупинено (код ${code})` });
        }
      });

      const deadline = Date.now() + 45000;
      while (Date.now() < deadline) {
        if (this.proc !== proc || proc.exitCode !== null) {
          this.onStatus({ state: "error", label: "Whisper завершився при старті" });
          this.starting = null;
          return false;
        }
        try {
          const r = await fetch(`http://127.0.0.1:${this.port}/`, { signal: AbortSignal.timeout(1000) });
          if (r.status < 500) {
            this.onStatus({ state: "ok", label: `Whisper Turbo · ${backend}` });
            this.starting = null;
            return true;
          }
        } catch {}
        await new Promise((r) => setTimeout(r, 250));
      }
      try { proc.kill(); } catch {}
      if (this.proc === proc) this.proc = null;
      this.onStatus({ state: "error", label: "Таймаут запуску Whisper" });
      this.starting = null;
      return false;
    })();

    return this.starting;
  }

  async restart(reason = "Перезапуск Whisper...") {
    const old = this.proc;
    this.proc = null;
    this.starting = null;
    try { old?.kill(); } catch {}
    this.onStatus({ state: "busy", label: reason });
    await new Promise((r) => setTimeout(r, 300));
    return this.ensure();
  }

  stop() {
    const old = this.proc;
    this.proc = null;
    this.starting = null;
    try { old?.kill(); } catch {}
    this.queue = [];
  }

  push(job, onSegment) {
    this.queue = this.queue.filter((item) => item.job.final || item.job.utteranceId !== job.utteranceId);
    if (!job.final) {
      this.queue = this.queue.filter((item) => item.job.final || item.job.source !== job.source);
    }
    if (this.queue.length > 8) {
      this.queue = this.queue.filter((item) => item.job.final).slice(-5);
    }
    this.queue.push({ job, onSegment });
    this.queue.sort((a, b) => Number(b.job.final) - Number(a.job.final));
    this.pump();
  }

  async pump() {
    if (this.busy) return;
    this.busy = true;
    try {
      while (this.queue.length) {
        const { job, onSegment } = this.queue.shift();

        // 1) Cloud Groq Whisper (fast, no GPU load).
        // Normally partials are skipped to save free quota, EXCEPT throttled user-mic partials for Voice-Follow teleprompter.
        if (cloudAsrAvailable()) {
          let pcmToSend = job.pcm;
          if (!job.final) {
            const voiceFollowActive = job.source === "user" && !!config.overlay.voiceFollow && !!state.answer.text && state.answer.status === "done";
            const nowTs = Date.now();
            if (!voiceFollowActive || (nowTs - (this.lastVoiceFollowCloudTs || 0)) < 1800) {
              continue;
            }
            this.lastVoiceFollowCloudTs = nowTs;
            // Send only the last ~4.5 seconds (16kHz) so cloud voice-follow is tiny and ultra-fast
            const maxSamples = 16000 * 4.5;
            if (pcmToSend && pcmToSend.length > maxSamples) {
              pcmToSend = pcmToSend.subarray(pcmToSend.length - maxSamples);
            }
          }
          const cloudT0 = Date.now();
          try {
            const cloudText = await transcribeViaGroq(pcmToSend);
            const cloudMs = Date.now() - cloudT0;
            if (job.final) {
              recordAsrUsage(pcmToSend, "groq");
              this.onStatus({ state: "ok", label: `Groq Whisper · хмара (${cloudMs}мс)` });
            }
            onSegment({ ...job, text: cleanTranscript(cloudText), ms: cloudMs });
            continue;
          } catch (e) {
            console.warn("Groq ASR failed, using local Whisper:", e.message);
            if (job.final) {
              this.onStatus({ state: "warn", label: "Groq недоступний → локальний Whisper" });
            }
          }
        }

        // 2) Local Whisper (CUDA/CPU)
        if (!(await this.ensure())) continue;

        const t0 = Date.now();
        try {
          const prof = getActiveProfile();
          const baseVocab = prof?.vocabulary?.length ? prof.vocabulary : config.vocabulary;
          const mergedVocab = [...new Set([...(baseVocab || []), ...(prof?.autoVocabulary || [])])].slice(0, 55);
          const wav = encodeWav(job.pcm);
          const form = new FormData();
          form.append("file", new Blob([new Uint8Array(wav)], { type: "audio/wav" }), "audio.wav");
          form.append("response_format", "verbose_json");
          form.append("language", config.language || "uk");
          form.append("temperature", "0");
          if (mergedVocab.length) {
            form.append("prompt", mergedVocab.join(", "));
          }

          const res = await fetch(`http://127.0.0.1:${this.port}/inference`, {
            method: "POST",
            body: form,
            signal: AbortSignal.timeout(12000)
          });
          if (!res.ok) {
            if (res.status >= 500) throw new Error(`Whisper HTTP ${res.status}`);
            continue;
          }
          const j = await res.json();
          const segs = j.segments || [];
          const noSpeech = segs.length ? Math.min(...segs.map((s) => s.no_speech_prob ?? 0)) : 0;
          const avgLogprob = segs.length ? segs.reduce((n, s) => n + (s.avg_logprob ?? 0), 0) / segs.length : 0;

          const elapsed = Date.now() - t0;
          if (job.final) {
            this.onStatus({ state: "ok", label: `Whisper Turbo · ${this.backendLabel} (${elapsed}мс)` });
          }

          if (noSpeech > 0.65 && avgLogprob < -1.0) {
            if (job.final) onSegment({ ...job, text: "", ms: elapsed });
            continue;
          }
          const text = cleanTranscript(j.text || "");
          onSegment({ ...job, text, ms: elapsed });
        } catch (e) {
          console.error("ASR error, auto-restarting Whisper:", e);
          await this.restart("Авто-відновлення Whisper...");
          if (job.final && !job._retried) {
            job._retried = true;
            this.queue.unshift({ job, onSegment });
          }
        }
      }
    } finally {
      this.busy = false;
    }
  }
}

// ============================================================================
// Question Detector
// ============================================================================
const SMALL_TALK_RE = /^(привіт|добрий день|доброго дня|вітаю|добрий вечір|дякую|до побачення|гарного дня|мене чути|чути мене|алло|окей|добре|гаразд|так|ні|угу|ага)[.!?,\s]*$/iu;

const QUESTION_TRIGGERS_RE = /(що таке|що це|що означає|як працює|як зробити|як реалізувати|у чому різниця|в чому різниця|чим відрізняється|навіщо|чому|коли|де|який|яка|яке|які|скільки|хто|розкажіть|розкажи|поясніть|поясни|опишіть|опиши|назвіть|назви|наведіть|наведи|покажіть|покажи|порівняйте|порівняй|чи є|чи можна|чи потрібно|що буде|що відбувається|what is|how does|how to|why|explain|describe|tell me|difference between)/iu;

function shouldAutoAnswer(text, source) {
  const clean = text.trim();
  if (!clean || clean.length < 3) return false;
  if (SMALL_TALK_RE.test(clean)) return false;

  const wordsCount = clean.split(/\s+/).filter(Boolean).length;
  const hasQuestionMark = clean.includes("?");
  const hasTrigger = QUESTION_TRIGGERS_RE.test(clean);

  if (source === "user") {
    if (!config.answerMicQuestions) return false;
    return hasQuestionMark || hasTrigger;
  }
  if (hasQuestionMark || hasTrigger) return true;
  if (config.answerAllRemote && wordsCount >= 2) return true;
  return false;
}

// ============================================================================
// LLM Streaming + Vision + Auto-Fallback Engine
// ============================================================================
async function* readSse(body, signal) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    while (true) {
      if (signal?.aborted) break;
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        let line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (line.startsWith("data:")) {
          const data = line.slice(5).trim();
          if (data && data !== "[DONE]") yield data;
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

function sanitizeApiKey(raw) {
  const s = String(raw || "");
  // If the user accidentally copied surrounding text or emojis along with the key, extract the real key!
  const extracted = s.match(/(gsk_[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{20,}|AQ\.[A-Za-z0-9_.-]{15,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,})/);
  if (extracted) return extracted[1];
  return s.replace(/^Bearer\s+/i, "").replace(/[^\x21-\x7E]+/g, "").replace(/["']/g, "");
}

function normalizeProviderAndModel(provider, model, apiKey) {
  const key = sanitizeApiKey(apiKey);
  let effProvider = provider || "gemini";
  let effModel = (model || "").trim();

  // Auto-detect provider by API key prefix so a Groq gsk_ key NEVER goes to OpenAI/Gemini by mistake!
  if (key.startsWith("gsk_")) {
    effProvider = "groq";
  } else if (key.startsWith("AIza")) {
    effProvider = "gemini";
  } else if (key.startsWith("sk-") && (effProvider === "gemini" || effProvider === "groq")) {
    effProvider = "openai";
  }

  if (effProvider === "groq") {
    if (!effModel || /^(gemini|gpt-|o1|o3|claude)/i.test(effModel)) {
      effModel = "llama-3.3-70b-versatile";
    }
  } else if (effProvider === "gemini") {
    if (!effModel || /^(llama|mixtral|gemma2-9b|gpt-|o1|o3)/i.test(effModel)) {
      effModel = "gemini-2.5-flash";
    }
  } else if (effProvider === "openai") {
    if (!effModel || /^(gemini|llama)/i.test(effModel)) {
      effModel = "gpt-4o-mini";
    }
  }

  return { provider: effProvider, model: effModel, apiKey: key };
}

// Strip inline <think>...</think> reasoning blocks emitted by Qwen3 / DeepSeek / reasoning models
class ThinkFilter {
  constructor() {
    this.inThink = false;
    this.pending = "";
  }
  push(chunk) {
    let s = this.pending + chunk;
    this.pending = "";
    let out = "";
    const tailPrefix = (str, tag) => {
      for (let n = Math.min(tag.length - 1, str.length); n > 0; n--) {
        if (tag.startsWith(str.slice(-n))) return str.slice(-n);
      }
      return "";
    };
    while (s.length) {
      if (this.inThink) {
        const end = s.indexOf("</think>");
        if (end < 0) {
          this.pending = tailPrefix(s, "</think>");
          return out;
        }
        s = s.slice(end + 8).replace(/^\s+/, "");
        this.inThink = false;
      } else {
        const start = s.indexOf("<think>");
        if (start < 0) {
          const keep = tailPrefix(s, "<think>");
          out += s.slice(0, s.length - keep.length);
          this.pending = keep;
          return out;
        }
        out += s.slice(0, start);
        s = s.slice(start + 7);
        this.inThink = true;
      }
    }
    return out;
  }
}

async function discoverLiveChatModels(baseUrl, headers, wantVision, signal) {
  try {
    const r = await fetch(`${baseUrl.replace(/\/+$/, "")}/models`, { headers, signal });
    if (!r.ok) return [];
    const j = await r.json();
    const ids = (j.data || j.models || []).map((m) => String(m.id || m.name || "")).filter(Boolean);
    const NON_CHAT = /whisper|tts|playai|guard|embed|moderation|safeguard|orpheus|audio|speech|allam|dall-e|sora/i;
    const chatIds = ids.filter((id) => !NON_CHAT.test(id));
    const score = (id) => {
      const l = id.toLowerCase();
      if (wantVision) {
        if (/scout|maverick|vision|4o/.test(l)) return 100;
        return 10;
      }
      if (/llama-4-maverick|llama-4-scout/.test(l)) return 95;
      if (/llama-3\.3-70b|llama.*70b/.test(l)) return 92;
      if (/qwen.*32b|qwen-qwq|qwen3/.test(l)) return 88;
      if (/kimi|gpt-oss-120b|gpt-oss/.test(l)) return 85;
      if (/llama-3\.1-8b|llama-3/.test(l)) return 80;
      if (/compound|gemma|mixtral|deepseek/.test(l)) return 75;
      return 50;
    };
    return chatIds.sort((a, b) => score(b) - score(a)).slice(0, 4);
  } catch {
    return [];
  }
}

async function streamFromSingleProvider(provCfg, { systemPrompt, userPrompt, imageBase64, maxTokens }, { onFirstToken, onChunk, onUsage }, signal) {
  const norm = normalizeProviderAndModel(provCfg.provider, provCfg.model, provCfg.apiKey);
  const provider = norm.provider;
  const apiKey = norm.apiKey;
  const model = norm.model;
  const customBaseUrl = provCfg.customBaseUrl;

  if (provider === "gemini") {
    if (!apiKey) throw new Error("Не вказано API ключ Gemini");
    const modelsToTry = [model, "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"].filter((v, i, a) => v && a.indexOf(v) === i);
    let res = null;
    let lastErrText = "";
    let usedModel = model;

    const userParts = [];
    if (imageBase64) {
      userParts.push({ inline_data: { mime_type: "image/png", data: imageBase64 } });
    }
    userParts.push({ text: userPrompt });

    for (const m of modelsToTry) {
      usedModel = m;
      const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(m)}:streamGenerateContent?alt=sse`;
      res = await fetch(endpoint, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-goog-api-key": apiKey
        },
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: systemPrompt }] },
          contents: [{ role: "user", parts: userParts }],
          generationConfig: {
            temperature: 0.3,
            maxOutputTokens: maxTokens
          }
        }),
        signal
      });
      if (res.ok && res.body) break;
      lastErrText = await res.text();
      if (res.status !== 404 && res.status !== 400 && res.status !== 503) break;
    }

    if (!res || !res.ok || !res.body) {
      throw new Error(`Gemini (${res?.status}): ${lastErrText.slice(0, 180)}`);
    }

    let gotFirst = false;
    for await (const data of readSse(res.body, signal)) {
      let j;
      try { j = JSON.parse(data); } catch { continue; }
      if (j.usageMetadata && onUsage) {
        onUsage({
          inputTokens: j.usageMetadata.promptTokenCount || 0,
          outputTokens: j.usageMetadata.candidatesTokenCount || 0,
          estimated: false
        });
      }
      for (const p of j.candidates?.[0]?.content?.parts || []) {
        if (p.text && !p.thought) {
          if (!gotFirst) {
            gotFirst = true;
            onFirstToken(usedModel);
          }
          onChunk(p.text, usedModel);
        }
      }
    }
    return usedModel;
  }

  // OpenAI / Groq / Ollama compatible
  if (provider !== "ollama" && !apiKey) {
    throw new Error(`Не вказано API ключ для ${provider}`);
  }
  const baseUrl = provider === "groq"
    ? "https://api.groq.com/openai/v1"
    : provider === "ollama"
    ? "http://127.0.0.1:11434/v1"
    : (customBaseUrl || "https://api.openai.com/v1");

  let targetModel = model || (provider === "groq" ? "llama-3.3-70b-versatile" : "gpt-4o-mini");
  if (imageBase64 && provider === "groq" && !/vision|scout|maverick/i.test(targetModel)) {
    targetModel = "meta-llama/llama-4-scout-17b-16e-instruct";
  }

  const headers = { "content-type": "application/json" };
  if (apiKey && provider !== "ollama") {
    headers["authorization"] = `Bearer ${apiKey}`;
  }

  const userContent = imageBase64
    ? [
        { type: "text", text: userPrompt },
        { type: "image_url", image_url: { url: `data:image/png;base64,${imageBase64}` } }
      ]
    : userPrompt;

  const postChat = (m) => {
    const bodyObj = {
      model: m,
      stream: true,
      temperature: 0.3,
      max_tokens: maxTokens,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userContent }
      ]
    };
    if (provider === "openai" || provider === "groq") {
      bodyObj.stream_options = { include_usage: true };
    }
    return fetch(`${baseUrl.replace(/\/+$/, "")}/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify(bodyObj),
      signal
    });
  };

  let res = await postChat(targetModel);
  let lastErrText = "";

  if (!res.ok || !res.body) {
    lastErrText = await res.text();
    // If configured model was retired / unavailable on this account, auto-discover live models!
    if (res.status === 404 || (res.status === 400 && /decommission|not_found|does not exist|not supported|invalid/i.test(lastErrText))) {
      const liveModels = await discoverLiveChatModels(baseUrl, headers, !!imageBase64, signal);
      for (const cand of liveModels) {
        if (cand === targetModel) continue;
        const r2 = await postChat(cand);
        if (r2.ok && r2.body) {
          res = r2;
          targetModel = cand;
          // Auto-update stored model if this matches our saved config so future calls are instant
          if (provider === config.fallback?.provider && config.fallback?.model !== cand && !imageBase64) {
            config.fallback.model = cand;
            saveConfig(config);
          } else if (provider === config.provider && config.model !== cand && !imageBase64) {
            config.model = cand;
            saveConfig(config);
          }
          break;
        }
        lastErrText = await r2.text();
      }
    }
  }

  if (!res.ok || !res.body) {
    throw new Error(`${provider} (${res.status}): ${lastErrText.slice(0, 220)}`);
  }

  let gotFirst = false;
  const thinkFilter = new ThinkFilter();
  for await (const data of readSse(res.body, signal)) {
    let j;
    try { j = JSON.parse(data); } catch { continue; }
    if (j.usage && onUsage) {
      onUsage({
        inputTokens: j.usage.prompt_tokens || 0,
        outputTokens: j.usage.completion_tokens || 0,
        estimated: false
      });
    }
    const rawDelta = j.choices?.[0]?.delta?.content;
    if (!rawDelta) continue;
    const delta = thinkFilter.push(rawDelta);
    if (delta) {
      if (!gotFirst) {
        gotFirst = true;
        onFirstToken(targetModel);
      }
      onChunk(delta, targetModel);
    }
  }
  return targetModel;
}

function canUseFallback() {
  const fb = config.fallback;
  if (!fb || !fb.enabled) return false;
  if (fb.provider === "ollama") return true;
  return !!(fb.apiKey && fb.apiKey.trim().length > 5);
}

// ============================================================================
// Consistency Memory: keep answers consistent when a teacher repeats a question
// ============================================================================
const REPEAT_STOP_WORDS = new Set([
  "що", "це", "таке", "як", "де", "ви", "ти", "робили", "робив", "поясніть", "поясни",
  "розкажіть", "розкажи", "покажіть", "покажи", "скажіть", "скажи", "чому", "навіщо",
  "коли", "який", "яка", "яке", "які", "чи", "або", "та", "і", "й", "у", "в", "з", "зі",
  "із", "на", "до", "від", "про", "для", "за", "по", "ще", "раз", "знову", "так", "ні",
  "можете", "можна", "уточніть", "повторіть", "тобто", "ну", "ось", "там", "тут", "у",
  "вас", "тебе", "вже", "це", "звіт", "звіті", "робота", "лаба", "лабораторна", "the",
  "what", "how", "why", "is", "are", "you", "your", "can", "tell", "explain", "again"
]);

function questionStems(text) {
  const words = String(text || "").toLowerCase().match(/[a-zа-яіїєґ0-9]+/gi) || [];
  const out = new Set();
  for (const w of words) {
    if (w.length <= 2 && !/^\d+$/.test(w)) continue;
    if (REPEAT_STOP_WORDS.has(w)) continue;
    out.add(w.length >= 6 ? w.slice(0, 5) : w.length >= 4 ? w.slice(0, 4) : w);
  }
  return out;
}

function cleanAnswerForMemory(raw, maxLen = 280) {
  const s = String(raw || "")
    .split("🔮")[0]
    .replace(/📍[^\n]*\n?/g, "")
    .replace(/💡[^\n]*\n?/g, "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
  return s.length > maxLen ? `${s.slice(0, maxLen).trim()}…` : s;
}

function findMatchingPreviousAnswer(history, questionText) {
  if (!Array.isArray(history) || !history.length || !questionText) return null;
  const qStems = questionStems(questionText);
  if (qStems.size === 0) return null;

  let best = null;
  let bestScore = 0;
  for (const item of history.slice(0, 20)) {
    if (!item?.question || !item?.answer) continue;
    const hStems = questionStems(item.question);
    if (!hStems.size) continue;
    let common = 0;
    for (const s of qStems) if (hStems.has(s)) common++;
    if (!common) continue;
    const denom = Math.min(qStems.size, hStems.size);
    const overlap = common / Math.max(1, denom);
    const jaccard = common / Math.max(1, qStems.size + hStems.size - common);
    const score = overlap * 0.65 + jaccard * 0.35;
    if ((common >= 2 && overlap >= 0.55) || (common >= 1 && qStems.size <= 2 && hStems.size <= 2 && jaccard >= 0.5)) {
      if (score > bestScore) {
        bestScore = score;
        best = item;
      }
    }
  }
  if (!best) return null;
  const cleanPrev = cleanAnswerForMemory(best.answer, 140);
  const firstSent = cleanPrev.split(/(?<=[.!?…])\s+/)[0] || cleanPrev;
  return {
    question: best.question,
    summary: firstSent,
    fullPrev: cleanAnswerForMemory(best.answer, 340),
    time: best.time
  };
}

function buildPreviousAnswersContext(history, questionText) {
  if (!Array.isArray(history) || !history.length) return "";
  const recent = history.slice(0, 6).filter((h) => h?.question && h?.answer);
  if (!recent.length) return "";

  const lines = recent.map((h, idx) => `${idx + 1}. Питання: «${h.question}»\n   Моя попередня відповідь: ${cleanAnswerForMemory(h.answer, 260)}`);
  const match = findMatchingPreviousAnswer(history, questionText);

  const repeatBlock = match
    ? `\nУВАГА — СХОЖЕ, ЦЕ ПОВТОР АБО УТОЧНЕННЯ ПОПЕРЕДНЬОГО ПИТАННЯ («${match.question}»):
Моя попередня відповідь була: «${match.fullPrev}».
- ОБОВ'ЯЗКОВО збережи ТІ САМІ факти, цифри, команди, приклади і висновок!
- НЕ вигадуй нову версію й НЕ змінюй позицію — це виглядатиме підозріло.
- Формулюй природно й трохи коротше, НЕ копіюй дослівно як робот (можеш почати невимушено: «Так, я власне про це і казав — …» або «Якщо коротко — …»).`
    : "";

  return `\n\n<previous_session_answers>
МОЇ ПОПЕРЕДНІ ВІДПОВІДІ НА ЦЬОМУ ЗАХИСТІ (ЗАЛІЗНЕ ПРАВИЛО УЗГОДЖЕНОСТІ!):
${lines.join("\n")}
- Ніколи не супереч тому, що я вже сказав вище. Тримай єдину лінію, одні й ті самі цифри, назви та приклади.${repeatBlock}
</previous_session_answers>`;
}

async function streamLlmAnswer({ question, kind, imageBase64, screenMode, transcript, history, onDelta, onDone, onError, signal }) {
  const prof = getActiveProfile();
  const rolePrompt = prof?.rolePrompt || config.customRolePrompt;
  const effectiveAnswerLang = prof?.answerLang || config.answerLang || "uk";

  const langMap = { uk: "українською мовою", en: "in English", ru: "на русском языке" };
  const targetLang = effectiveAnswerLang === "auto"
    ? (/[іїєґ]/i.test(question) ? "uk" : /[а-яё]/i.test(question) ? "ru" : "en")
    : effectiveAnswerLang;

  const { knowledgeBlock, hasReportPages } = config.useKnowledge
    ? buildReportKnowledgeContext(prof, question, { fullMode: kind === "deep" })
    : { knowledgeBlock: "", hasReportPages: false };

  const consistencyBlock = !imageBase64 && kind !== "test"
    ? buildPreviousAnswersContext(history || state.history, question)
    : "";

  const studentStyleRule = config.studentDefenseMode
    ? `\n\nСТИЛЬ ЖИВОГО СТУДЕНТА (АНТИ-ПАЛЕВО!):
- Пиши природною розмовною мовою студента, який сам робив цю лабораторну (від першої особи: «У мене тут...», «Я перевіряв це через...», «По суті, це потрібно щоб...»).
- ЗАБОРОНЕНО використовувати штучні книжні штампи («фундаментальний механізм», «слід зазначити», «у сучасному світі»). Речення мають легко читатися вголос без запинок!
- Якщо у <full_lab_report> є мої конкретні цифри, мій номер варіанта, мої IP-адреси, мої команди чи назви змінних у коді — ОБОВ'ЯЗКОВО опирайся саме на них, а не на абстрактні приклади!
- Після основної відповіді та булітів додай 1 короткий рядок:
  💡 На пальцях (для тебе): [пояснення суті максимально простими побутовими словами в 1 речення, щоб я сам миттєво зрозумів логіку]`
    : "";

  const reportLocatorRule = hasReportPages
    ? `\n\nНАВІГАЦІЯ ПО ЗВІТУ (ВАЖЛИВО!):
- Якщо співрозмовник питає, ДЕ у звіті/роботі щось виконано чи показано (напр. «де ви робили трасування?», «покажіть таблицю», «що на 3 малюнку?», «на якій сторінці висновки?», «який у вас варіант?»), АБО якщо тема питання прямо присутня на конкретній сторінці мого звіту:
  У НАЙПЕРШОМУ РЯДКУ відповіді обов'язково виведи точний вказівник з іконкою 📍 строго в один рядок:
  📍 У звіті: Сторінка X, Рисунок Y (Малюнок Y) — [коротко що саме там]
  (Вказуй ТІЛЬКИ реальні сторінки та номери рисунків/таблиць із мого звіту. Якщо рисунка на тій сторінці немає — вкажи сторінку та розділ: 📍 У звіті: Сторінка X — [назва розділу/завдання]).
- Одразу з наступного рядка під 📍 напиши готову усну відповідь від першої особи та короткі буліти по суті.
- Якщо ж питання суто теоретичне і в завантаженому звіті його немає — НЕ вигадуй номерів сторінок (не пиши рядок 📍), а просто дай повну й зрозумілу відповідь зі своїх знань!`
    : "";

  const followUpRule = config.predictFollowUps
    ? `\n\nНаприкінці відповіді з нового рядка ОБОВ'ЯЗКОВО додай короткий блок із 2 найімовірніших зустрічних питань співрозмовника точно у такому форматі:
🔮 Можуть спитати далі:
• [Коротке зустрічне питання 1]? → [Точна відповідь в 1 речення]
• [Коротке зустрічне питання 2]? → [Точна відповідь в 1 речення]`
    : "";

  let formatInstruction = "";
  let userPrompt = "";
  let maxTokens = kind === "deep" ? 1300 : 650;

  if (imageBase64) {
    maxTokens = 1400;
    if (screenMode === "code") {
      formatInstruction = `Проаналізуй зображення з екрана (${langMap[targetLang]}):
1. Коротко поясни суть задачі або помилки (1-2 речення).
2. Напиши готовий, чистий, робочий код із короткими поясненнями та складністю.${followUpRule}`;
      userPrompt = "Розв'яжи задачу або виправ код, показаний на цьому знімку екрана.";
    } else if (screenMode === "deep") {
      formatInstruction = `Детально розбери все, що показано на цьому знімку екрана (${langMap[targetLang]}): поясни схему/код/тест, дай точні відповіді та ключові висновки.${followUpRule}`;
      userPrompt = "Зроби детальний розбір цього знімка екрана.";
    } else {
      formatInstruction = `Проаналізуй знімок екрана (${langMap[targetLang]}):
- Якщо це **тест із варіантами відповідей** — у першому ж рядку чітко вкажи **ПРАВИЛЬНУ ВІДПОВІДЬ (букву і точний текст варіанта)** жирним шрифтом, а нижче коротко поясни чому.
- Якщо це **схема мережі, Wireshark, консоль або технічне питання** — дай пряму готову відповідь від першої особи (1-3 речення для озвучування) + 3-4 ключові буліти.${followUpRule}`;
      userPrompt = "Дай точну відповідь по цьому знімку екрана прямо зараз.";
    }
  } else {
    const recentDialogue = transcript.slice(kind === "deep" ? -10 : -6).map((s) => `${s.source === "remote" ? "Співрозмовник" : "Я"}: ${s.text}`).join("\n");
    if (kind === "simplify") {
      formatInstruction = `Перепиши відповідь на питання (${langMap[targetLang]}) МАКСИМАЛЬНО ПРОСТИМИ СВОЇМИ СЛОВАМИ — так, ніби студент пояснює викладачу своїми словами без жодного складного терміна, коротко (2–3 прості розмовні речення) + 1 побутова аналогія «💡 На пальцях: ...».`;
    } else if (kind === "test") {
      formatInstruction = `Користувач скопіював текст питання або тесту (можливо з варіантами відповідей A/B/C/D, кількома питаннями або завданням на код). Дай готову відповідь (${langMap[targetLang]}):
- Якщо це тест із варіантами — для КОЖНОГО питання в першому рядку жирним: **Відповідь: <буква>) <текст варіанта>**, і одним реченням чому.
- Якщо правильних відповідей кілька — перелічи всі.
- Якщо це відкрите питання — 1–2 речення для відповіді вголос + 2–3 короткі буліти.
- Якщо це задача або код — коротке пояснення і готовий код.
Без вступів і мета-порад.`;
    } else if (kind === "deep") {
      formatInstruction = `Дай детальну, структуровану відповідь (${langMap[targetLang]}):
1. **Суть / Визначення** (простими словами, щоб одразу відповісти).
2. **Як це працює / Ключові деталі** (маркований список 3-5 пунктів).
3. **Приклад або команда з моєї роботи** (якщо доречно).${followUpRule}`;
    } else {
      formatInstruction = `Дай відповідь (${langMap[targetLang]}) у форматі зручної шпаргалки для читання вголос прямо зараз:
Найпершим реченням (після рядка 📍, якщо він є) напиши **1 коротку природну фразу-початок** (до 15 слів), щоб я міг почати говорити вголос без паузи.
Одразу далі додай 1 речення по суті та **2-4 короткі тези (буліти •)** з конкретикою.
Без вступів типу "Ось відповідь", без мета-порад.${followUpRule}`;
    }

    userPrompt = `${recentDialogue ? `Останні репліки розмови:\n${recentDialogue}\n\n` : ""}Питання / репліка співрозмовника:\n«${question}»\n\nДай чітку відповідь прямо зараз:`;
  }

  const systemPrompt = `${rolePrompt}${studentStyleRule}${reportLocatorRule}${consistencyBlock}\n\n${formatInstruction}${knowledgeBlock}`;
  const t0 = Date.now();
  let fullText = "";
  let firstTokenMs = null;

  const primaryCfg = {
    provider: config.provider,
    apiKey: config.apiKey,
    model: config.model,
    customBaseUrl: config.customBaseUrl
  };

  // ===== AI Race Mode (Primary + Fallback simultaneously, fastest first token wins!) =====
  if (config.raceProviders !== false && !imageBase64 && canUseFallback()) {
    const fb = config.fallback;
    const ctrls = [new AbortController(), new AbortController()];
    const onOuterAbort = () => ctrls.forEach((c) => c.abort());
    signal?.addEventListener("abort", onOuterAbort);

    let winner = null; // 0 = primary, 1 = fallback
    const errors = [null, null];
    const done = [false, false];
    let finished = false;

    const finishErrorIfBothFailed = () => {
      if (finished || signal?.aborted || winner !== null) return;
      if (done[0] && done[1]) {
        finished = true;
        onError(`Основний ШІ: ${errors[0] || "помилка"} | Запасний ШІ: ${errors[1] || "помилка"}`);
      }
    };

    const runRacer = async (idx, cfgObj, tag) => {
      let racerUsage = null;
      try {
        const usedModel = await streamFromSingleProvider(
          cfgObj,
          { systemPrompt, userPrompt, imageBase64: null, maxTokens },
          {
            onFirstToken: () => {
              if (signal?.aborted || finished) return;
              if (winner === null) {
                winner = idx;
                firstTokenMs = Date.now() - t0;
                ctrls[1 - idx].abort();
              }
            },
            onUsage: (u) => { racerUsage = u; },
            onChunk: (chunk, m) => {
              if (signal?.aborted || finished || winner !== idx) return;
              fullText += chunk;
              onDelta(fullText, firstTokenMs, tag ? `${tag} ${m}` : m);
            }
          },
          ctrls[idx].signal
        );
        done[idx] = true;
        if (winner === idx && !finished && !signal?.aborted) {
          finished = true;
          const totalMs = Date.now() - t0;
          const ftMs = firstTokenMs ?? totalMs;
          recordLlmUsage({
            provider: cfgObj.provider,
            model: usedModel,
            kind,
            inputTokens: racerUsage?.inputTokens || estimateTokens(systemPrompt + userPrompt),
            outputTokens: racerUsage?.outputTokens || estimateTokens(fullText),
            firstTokenMs: ftMs,
            totalMs,
            estimated: !racerUsage,
            racedWin: true
          });
          onDone(fullText, ftMs, totalMs, tag ? `${tag} ${usedModel} (${cfgObj.provider})` : usedModel);
        }
      } catch (err) {
        done[idx] = true;
        if (signal?.aborted || finished) return;
        if (winner === idx) {
          finished = true;
          onError(err instanceof Error ? err.message : String(err));
          return;
        }
        errors[idx] = err instanceof Error ? err.message : String(err);
        finishErrorIfBothFailed();
      }
    };

    try {
      await Promise.all([
        runRacer(0, primaryCfg, ""),
        runRacer(1, fb, "🏁")
      ]);
    } finally {
      signal?.removeEventListener("abort", onOuterAbort);
    }
    return;
  }

  // Watchdog controller for first token so primary hang triggers fast fallback
  const primaryCtrl = new AbortController();
  const onOuterAbort = () => primaryCtrl.abort();
  signal?.addEventListener("abort", onOuterAbort);
  const firstTokenTimeoutMs = imageBase64 ? 16000 : 9500;
  let primaryTimedOut = false;
  let ftTimer = setTimeout(() => {
    if (firstTokenMs === null && canUseFallback()) {
      primaryTimedOut = true;
      primaryCtrl.abort();
    }
  }, firstTokenTimeoutMs);

  try {
    let primUsage = null;
    const usedModel = await streamFromSingleProvider(
      primaryCfg,
      { systemPrompt, userPrompt, imageBase64, maxTokens },
      {
        onFirstToken: (m) => {
          clearTimeout(ftTimer);
          firstTokenMs = Date.now() - t0;
        },
        onUsage: (u) => { primUsage = u; },
        onChunk: (chunk, m) => {
          fullText += chunk;
          onDelta(fullText, firstTokenMs, m);
        }
      },
      primaryCtrl.signal
    );
    clearTimeout(ftTimer);
    const totalMs = Date.now() - t0;
    const ftMs = firstTokenMs ?? totalMs;
    recordLlmUsage({
      provider: primaryCfg.provider,
      model: usedModel,
      kind: imageBase64 ? "vision" : kind,
      inputTokens: primUsage?.inputTokens || (estimateTokens(systemPrompt + userPrompt) + (imageBase64 ? 260 : 0)),
      outputTokens: primUsage?.outputTokens || estimateTokens(fullText),
      firstTokenMs: ftMs,
      totalMs,
      estimated: !primUsage,
      racedWin: false
    });
    onDone(fullText, ftMs, totalMs, usedModel);
  } catch (primaryErr) {
    clearTimeout(ftTimer);
    if (signal?.aborted) return;

    // Auto-Fallback if primary failed before streaming partial text
    if (!fullText && canUseFallback()) {
      const fb = config.fallback;
      console.warn("Primary provider failed, switching to fallback:", primaryTimedOut ? "timeout" : primaryErr);
      state.status.llm = { state: "warn", label: `⚡ Перехід на запасний ШІ (${fb.provider})...` };
      broadcastState();

      try {
        const fbStart = Date.now();
        let fbUsage = null;
        const usedFbModel = await streamFromSingleProvider(
          fb,
          { systemPrompt, userPrompt, imageBase64, maxTokens },
          {
            onFirstToken: () => {
              firstTokenMs = Date.now() - fbStart;
            },
            onUsage: (u) => { fbUsage = u; },
            onChunk: (chunk, m) => {
              fullText += chunk;
              onDelta(fullText, firstTokenMs, `⚡ ${m}`);
            }
          },
          signal
        );
        const totalMs = Date.now() - t0;
        const ftMs = firstTokenMs ?? (Date.now() - fbStart);
        recordLlmUsage({
          provider: fb.provider,
          model: usedFbModel,
          kind: imageBase64 ? "vision" : kind,
          inputTokens: fbUsage?.inputTokens || (estimateTokens(systemPrompt + userPrompt) + (imageBase64 ? 260 : 0)),
          outputTokens: fbUsage?.outputTokens || estimateTokens(fullText),
          firstTokenMs: ftMs,
          totalMs,
          estimated: !fbUsage,
          racedWin: false
        });
        onDone(fullText, ftMs, totalMs, `⚡ ${usedFbModel} (${fb.provider})`);
        return;
      } catch (fbErr) {
        if (signal?.aborted) return;
        onError(`Основний ШІ: ${primaryErr.message || primaryErr} | Запасний ШІ: ${fbErr.message || fbErr}`);
        return;
      }
    }

    onError(primaryErr instanceof Error ? primaryErr.message : String(primaryErr));
  } finally {
    signal?.removeEventListener("abort", onOuterAbort);
  }
}

// ============================================================================
// App State & Window Management
// ============================================================================
let config = loadConfig();
let whisper = null;
let dashboardWin = null;
let overlayWin = null;
let pickerWin = null;
let tray = null;
let quitting = false;
let currentAbort = null;
let figureAttemptDone = false;

const state = {
  listening: false,
  clickThrough: false,
  status: {
    asr: { state: "off", label: "Очікування" },
    mic: { state: "off", label: "Вимк." },
    system: { state: "off", label: "Вимк." },
    llm: { state: "ok", label: "Готовий" },
    protection: { state: "ok", label: "Невидимий для Zoom/Meet" }
  },
  levels: { user: 0, remote: 0 },
  partial: { user: "", remote: "" },
  transcript: [],
  activeQuestion: null,
  answer: {
    status: "idle",
    kind: "quick",
    text: "",
    model: "",
    firstTokenMs: null,
    latencyMs: null,
    error: null
  },
  history: [],
  knowledgeCount: 0,
  sessionId: null,
  trainer: { status: "idle", questions: [], index: 0, results: [], awaitingVoice: false, error: null, lastResult: null }
};

function safeConfig() {
  return {
    ...config,
    apiKey: undefined,
    hasApiKey: !!(config.apiKey && config.apiKey.length > 5),
    groqAvailable: !!getGroqKey(),
    apiKeyMasked: config.apiKey ? `${config.apiKey.slice(0, 6)}...${config.apiKey.slice(-4)}` : "",
    fallback: {
      ...config.fallback,
      apiKey: undefined,
      hasApiKey: !!(config.fallback?.apiKey && config.fallback.apiKey.length > 5),
      apiKeyMasked: config.fallback?.apiKey ? `${config.fallback.apiKey.slice(0, 6)}...${config.fallback.apiKey.slice(-4)}` : ""
    }
  };
}

function summarizeProfiles() {
  return profiles.map((p) => {
    const docMap = new Map();
    for (const c of p.chunks || []) {
      const dn = c.docName || "Нотатки";
      if (!docMap.has(dn)) {
        docMap.set(dn, { name: dn, chunks: 0, pages: null, role: c.docRole || "report" });
      }
      const d = docMap.get(dn);
      d.chunks += 1;
      if (c.page != null) d.pages = Math.max(d.pages || 0, c.page);
    }
    const docs = [...docMap.values()];
    const reportDocs = docs.filter((d) => d.role === "report");
    const activeReportDoc = p.activeReportDoc && (p.activeReportDoc === "__all__" || reportDocs.some((d) => d.name === p.activeReportDoc))
      ? p.activeReportDoc
      : (reportDocs[0]?.name || null);

    return {
      id: p.id,
      name: p.name,
      answerLang: p.answerLang,
      rolePrompt: p.rolePrompt,
      vocabulary: p.vocabulary,
      autoVocabulary: p.autoVocabulary || [],
      folderPath: p.folderPath || null,
      activeReportDoc,
      chunksCount: (p.chunks || []).length,
      reportMaps: p.reportMaps || {},
      defensePack: p.defensePack || null,
      documents: docs
    };
  });
}

function broadcastState() {
  const prof = getActiveProfile();
  state.knowledgeCount = (prof?.chunks || []).length;
  state.sessionId = currentSession?.id || null;
  const payload = {
    state,
    config: safeConfig(),
    profiles: summarizeProfiles(),
    activeProfileId: prof?.id
  };
  for (const w of [dashboardWin, overlayWin]) {
    if (w && !w.isDestroyed()) {
      w.webContents.send("sufler:state", payload);
    }
  }
}

function archiveCurrentAnswerIfDone() {
  if (state.activeQuestion && state.answer.text && state.answer.status === "done") {
    const entry = {
      id: state.activeQuestion.id,
      question: state.activeQuestion.text,
      answer: state.answer.text,
      time: state.activeQuestion.time,
      model: state.answer.model,
      kind: state.answer.kind
    };
    state.history.unshift(entry);
    if (state.history.length > 80) state.history.pop();
  }
}

// ---------------------------------------------------------------------------
// Smart merging: the speaker may ask one question in several pieces with pauses
// ---------------------------------------------------------------------------
let pendingQ = null;

function clearPendingQuestion() {
  if (pendingQ) {
    clearTimeout(pendingQ.timer);
    pendingQ = null;
  }
}

function schedulePendingQuestion(text, source) {
  const base = Number(config.mergeDelayMs ?? 1100);
  if (pendingQ && pendingQ.source === source) {
    clearTimeout(pendingQ.timer);
    pendingQ.text = `${pendingQ.text} ${text}`.trim();
  } else {
    clearPendingQuestion();
    pendingQ = { text, source, startedAt: Date.now(), timer: null };
  }
  const endsWithQuestion = /[?？]\s*$/.test(pendingQ.text);
  const wordCount = pendingQ.text.split(/\s+/).filter(Boolean).length;
  const looksComplete = endsWithQuestion || (wordCount >= 5 && QUESTION_TRIGGERS_RE.test(pendingQ.text)) || wordCount >= 9;
  const delay = looksComplete ? Math.min(120, base) : base;
  const fire = () => {
    const p = pendingQ;
    if (!p) return;
    // the speaker is still talking -> keep waiting (max 6 s)
    if (state.partial[p.source] && Date.now() - p.startedAt < 6000) {
      p.timer = setTimeout(fire, 500);
      return;
    }
    pendingQ = null;
    triggerAnswer(p.text, p.source, "quick");
  };
  pendingQ.timer = setTimeout(fire, delay);
}

// ---------------------------------------------------------------------------
// Report figures: thumbnails of screenshots from the uploaded .docx report
// ---------------------------------------------------------------------------
const figureCache = new Map();
const FIG_RE = /(?:Рисун\w*|Малюн\w*|Рис\.?|Мал\.?|Скріншот\w*)\s*[№#]?\s*(\d+)/iu;
const PAGE_RE = /Сторін\w*\s*(\d+)/iu;

function reportImagesDir(docName) {
  const safe = String(docName).replace(/[^\p{L}\p{N}._-]+/gu, "_").slice(0, 80) || "doc";
  return path.join(DATA_DIR, "report-images", safe);
}

function removeReportImages(docName) {
  try { fs.rmSync(reportImagesDir(docName), { recursive: true, force: true }); } catch {}
}

function findFigureForAnswer(answerText) {
  const prof = getActiveProfile();
  const all = [];
  for (const [doc, arr] of Object.entries(prof?.reportImages || {})) {
    for (const m of arr || []) all.push({ doc, ...m });
  }
  if (!all.length) return null;
  const line = (String(answerText).match(/📍[^\n]*/) || [])[0];
  if (!line) return null;
  const figM = line.match(FIG_RE);
  const pageM = line.match(PAGE_RE);
  let cands = all;
  if (pageM) cands = cands.filter((i) => String(i.page) === pageM[1]);
  if (figM) {
    const exact = (list) => list.find((i) => ((i.caption || "").match(FIG_RE) || [])[1] === figM[1] && !i.auto);
    const hit = exact(cands) || exact(all);
    if (hit) return hit;
    return cands.length === 1 ? cands[0] : null;
  }
  return pageM && cands.length === 1 ? cands[0] : null;
}

function loadFigureDataUrl(meta) {
  const p = path.join(reportImagesDir(meta.doc), meta.file);
  if (!fs.existsSync(p)) return null;
  const img = electron.nativeImage.createFromPath(p);
  if (img.isEmpty()) return null;
  const { width } = img.getSize();
  const out = width > 640 ? img.resize({ width: 640, quality: "good" }) : img;
  return `data:image/jpeg;base64,${out.toJPEG(82).toString("base64")}`;
}

function maybeAttachFigure(text, final) {
  if (state.answer.figure) return;
  if (!final && figureAttemptDone) return;
  if (!final && !/📍[^\n]*\n/.test(text)) return;
  if (!final) figureAttemptDone = true;
  try {
    const meta = findFigureForAnswer(text);
    if (!meta) return;
    const id = `${meta.doc}|${meta.file}`;
    if (!figureCache.has(id)) {
      const url = loadFigureDataUrl(meta);
      if (!url) return;
      figureCache.set(id, url);
    }
    state.answer.figure = { id, caption: meta.caption, page: meta.page, desc: meta.desc || "" };
  } catch (e) {
    console.warn("figure attach failed:", e);
  }
}

function instantLocateInReport(prof, questionText) {
  if (!prof || !config.useKnowledge || !questionText) return { hint: null, figure: null };
  const activeDoc = prof.activeReportDoc && prof.activeReportDoc !== "__all__" ? prof.activeReportDoc : null;
  const reportChunks = (prof.chunks || []).filter((c) => (c.docRole || "report") === "report" && (!activeDoc || c.docName === activeDoc));
  if (!reportChunks.length) return { hint: null, figure: null };

  const allImgs = [];
  for (const [doc, arr] of Object.entries(prof.reportImages || {})) {
    if (activeDoc && doc !== activeDoc) continue;
    for (const m of arr || []) allImgs.push({ doc, ...m });
  }

  const q = String(questionText);
  const qFigM = q.match(FIG_RE);
  const qPageM = q.match(PAGE_RE);

  const mkFigObj = (meta) => {
    if (!meta) return null;
    const id = `${meta.doc}|${meta.file}`;
    if (!figureCache.has(id)) {
      const dataUrl = loadFigureDataUrl(meta);
      if (!dataUrl) return null;
      figureCache.set(id, dataUrl);
    }
    return { id, caption: meta.caption, page: meta.page, desc: meta.desc || "" };
  };

  // 1) Explicit figure number mentioned by teacher ("малюнок 3", "рисунок 2")
  if (qFigM) {
    const num = qFigM[1];
    const re = new RegExp(`(?:рисун\\w*|малюн\\w*|рис\\.?|мал\\.?)\\s*[№#]?\\s*${num}\\b`, "iu");
    const imgMatch = allImgs.find((i) => re.test(i.caption || "")) || allImgs.find((i) => String(i.order) === num);
    if (imgMatch) {
      const pgPart = imgMatch.page ? `Сторінка ${imgMatch.page}, ` : "";
      return {
        hint: `📍 У звіті: ${pgPart}${imgMatch.caption || `Рисунок ${num}`}`,
        figure: mkFigObj(imgMatch)
      };
    }
    const chMatch = reportChunks.find((c) => re.test(c.text || ""));
    if (chMatch?.page) {
      return { hint: `📍 У звіті: Сторінка ${chMatch.page}, Рисунок ${num}`, figure: null };
    }
  }

  // 2) Explicit page number mentioned ("на 7 сторінці")
  if (qPageM) {
    const pg = Number(qPageM[1]);
    const chMatch = reportChunks.find((c) => c.page === pg);
    const imgMatch = allImgs.find((i) => Number(i.page) === pg);
    if (chMatch || imgMatch) {
      const cap = imgMatch?.caption ? `, ${imgMatch.caption}` : "";
      return {
        hint: `📍 У звіті: Сторінка ${pg}${cap}`,
        figure: mkFigObj(imgMatch)
      };
    }
  }

  // 3) Keyword stem match against report figures & paged chunks (instant 0ms lookup!)
  const qWords = (q.toLowerCase().match(/[a-zа-яіїєґ0-9]{3,}/gi) || []);
  const stop = new Set(["що", "таке", "як", "де", "ви", "робили", "покажіть", "розкажіть", "поясніть", "звіт", "звіті", "робота", "лабораторна", "це", "там", "вас", "у", "на", "про", "для"]);
  const stems = [...new Set(qWords.filter((w) => !stop.has(w)).map((w) => w.length >= 6 ? w.slice(0, 5) : w.length >= 4 ? w.slice(0, 4) : w))];
  if (!stems.length) return { hint: null, figure: null };

  let bestImg = null;
  let bestImgScore = 0;
  for (const img of allImgs) {
    const hay = `${img.caption || ""} ${img.desc || ""}`.toLowerCase();
    let sc = 0;
    for (const s of stems) { if (hay.includes(s)) sc += s.length >= 5 ? 2 : 1; }
    if (sc > bestImgScore) { bestImgScore = sc; bestImg = img; }
  }
  if (bestImg && bestImgScore >= 2) {
    const pgPart = bestImg.page ? `Сторінка ${bestImg.page}, ` : "";
    return {
      hint: `📍 У звіті: ${pgPart}${bestImg.caption || "Скріншот"}`,
      figure: mkFigObj(bestImg)
    };
  }

  let bestChunk = null;
  let bestChunkScore = 0;
  for (const c of reportChunks) {
    if (!c.page) continue;
    const hay = `${c.section || ""} ${c.text || ""}`.toLowerCase();
    let sc = 0;
    for (const s of stems) { if (hay.includes(s)) sc += s.length >= 5 ? 2 : 1; }
    if (sc > bestChunkScore) { bestChunkScore = sc; bestChunk = c; }
  }
  if (bestChunk && bestChunkScore >= 2) {
    const samePageImg = allImgs.find((i) => Number(i.page) === Number(bestChunk.page));
    const secShort = String(bestChunk.section || "").replace(/^[^·]+·\s*/, "").slice(0, 50);
    return {
      hint: `📍 У звіті: Сторінка ${bestChunk.page}${secShort ? ` — ${secShort}` : ""}`,
      figure: mkFigObj(samePageImg)
    };
  }

  return { hint: null, figure: null };
}

function triggerAnswer(questionText, source = "remote", kind = "quick", extra = {}) {
  const qText = (questionText || "").trim();
  if (!qText) return;

  clearPendingQuestion();
  figureAttemptDone = false;

  if (currentAbort) {
    currentAbort.abort();
    currentAbort = null;
  }

  archiveCurrentAnswerIfDone();

  const qId = crypto.randomUUID();
  const timeStr = new Date().toLocaleTimeString("uk-UA", { hour: "2-digit", minute: "2-digit", second: "2-digit" });

  // Instant 0ms local report locator (page + figure thumbnail before LLM first token!)
  const instant = !extra.imageBase64 ? instantLocateInReport(getActiveProfile(), qText) : { hint: null, figure: null };
  // Instant 0ms check if teacher already asked a very similar question earlier in this session
  const repeatMatch = !extra.imageBase64 && kind !== "test" ? findMatchingPreviousAnswer(state.history, qText) : null;

  state.activeQuestion = {
    id: qId,
    text: extra.displayText || qText,
    source,
    time: timeStr
  };

  state.answer = {
    status: "streaming",
    kind,
    text: "",
    instantHint: instant.hint || null,
    repeatHint: repeatMatch ? `♻️ Раніше ти казав: ${repeatMatch.summary}` : null,
    figure: instant.figure || null,
    model: config.model,
    firstTokenMs: null,
    latencyMs: null,
    error: null
  };
  broadcastState();

  const ctrl = new AbortController();
  currentAbort = ctrl;

  streamLlmAnswer({
    question: qText,
    kind,
    imageBase64: extra.imageBase64 || null,
    screenMode: extra.screenMode || null,
    transcript: state.transcript,
    history: state.history,
    signal: ctrl.signal,
    onDelta: (text, firstTokenMs, usedModel) => {
      state.answer.text = text;
      maybeAttachFigure(text, false);
      state.answer.firstTokenMs = firstTokenMs;
      state.answer.model = usedModel;
      broadcastState();
    },
    onDone: (text, firstTokenMs, latencyMs, usedModel) => {
      state.answer.text = text;
      maybeAttachFigure(text, true);
      state.answer.status = "done";
      state.answer.firstTokenMs = firstTokenMs;
      state.answer.latencyMs = latencyMs;
      state.answer.model = usedModel;
      state.status.llm = { state: "ok", label: `${usedModel} · ${(firstTokenMs / 1000).toFixed(1)}с` };

      // Auto-save into persistent session history!
      if (!currentSession) startNewSessionRecord();
      const existingIdx = currentSession.items.findIndex((x) => x.id === qId);
      const record = { id: qId, time: timeStr, question: qText, answer: text, model: usedModel, kind };
      if (existingIdx >= 0) currentSession.items[existingIdx] = record;
      else currentSession.items.push(record);
      persistCurrentSession();

      broadcastState();
    },
    onError: (errMsg) => {
      state.answer.status = "error";
      state.answer.error = errMsg;
      state.status.llm = { state: "error", label: "Помилка запиту" };
      broadcastState();
    }
  });
}

function emitVoiceFollowSpeech(text, isFinal) {
  if (!config.overlay.voiceFollow || !text || !state.answer.text) return;
  if (overlayWin && !overlayWin.isDestroyed()) {
    overlayWin.webContents.send("sufler:voice-speech", { text, final: !!isFinal });
  }
}

function handleAsrSegment(seg) {
  if (!state.listening) return;

  if (!seg.final) {
    state.partial[seg.source] = seg.text;
    if (seg.source === "user" && seg.text) {
      emitVoiceFollowSpeech(seg.text, false);
    }
    broadcastState();
    return;
  }

  state.partial[seg.source] = "";
  const text = (seg.text || "").trim();
  if (!text) {
    broadcastState();
    return;
  }

  if (seg.source === "user") {
    emitVoiceFollowSpeech(text, true);
  }

  // Trainer: the user answers a rehearsal question by voice
  if (state.trainer?.awaitingVoice && seg.source === "user") {
    state.trainer.awaitingVoice = false;
    evaluateTrainerAnswer(text).catch((e) => console.warn("trainer voice eval failed:", e));
    broadcastState();
    return;
  }

  if (seg.source === "user") {
    const lastRemote = [...state.transcript].reverse().find((t) => t.source === "remote");
    if (lastRemote && Date.now() - lastRemote.ts < 3500 && lastRemote.text.toLowerCase() === text.toLowerCase()) {
      return;
    }
  }

  const timeStr = new Date().toLocaleTimeString("uk-UA", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const item = {
    id: seg.utteranceId || crypto.randomUUID(),
    source: seg.source,
    text,
    ts: Date.now(),
    time: timeStr
  };
  state.transcript.push(item);
  if (state.transcript.length > 150) state.transcript.shift();

  if (!currentSession) startNewSessionRecord();
  currentSession.transcript.push({ time: timeStr, source: seg.source, text });
  persistCurrentSession();

  const wordsCount = text.split(/\s+/).filter(Boolean).length;
  const continuesPending = !!pendingQ && pendingQ.source === seg.source && wordsCount >= 2;
  if ((config.autoAnswer && shouldAutoAnswer(text, seg.source)) || continuesPending) {
    // wait a moment: the speaker may continue the same question after a pause
    schedulePendingQuestion(text, seg.source);
  }
  broadcastState();
}

// Windows creation
const preloadPath = path.join(__dirname, "preload.js");

function createDashboard() {
  const win = new electron.BrowserWindow({
    width: 1200,
    height: 800,
    minWidth: 900,
    minHeight: 600,
    title: "AI Sufler — Панель керування",
    backgroundColor: "#0b0e14",
    autoHideMenuBar: true,
    webPreferences: {
      preload: preloadPath,
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false
    }
  });
  win.loadFile(path.join(__dirname, "dashboard.html"));
  win.setContentProtection(!!config.overlay.protect);
  win.on("close", (e) => {
    if (!quitting) {
      e.preventDefault();
      win.hide();
    }
  });
  return win;
}

function getCameraBounds() {
  const wa = electron.screen.getPrimaryDisplay().workArea;
  const width = 650;
  const height = 280;
  return {
    x: wa.x + Math.round((wa.width - width) / 2),
    y: wa.y + 8,
    width,
    height
  };
}

function getDefaultCornerBounds() {
  const wa = electron.screen.getPrimaryDisplay().workArea;
  return {
    x: wa.x + wa.width - 520 - 24,
    y: wa.y + 24,
    width: 520,
    height: 370
  };
}

function ensureVisibleOverlayBounds(b) {
  if (!b || typeof b.x !== "number" || typeof b.y !== "number") {
    return getDefaultCornerBounds();
  }
  const width = Math.max(320, Math.min(1200, Math.round(b.width || 520)));
  const height = Math.max(150, Math.min(900, Math.round(b.height || 370)));
  const displays = electron.screen.getAllDisplays();
  const isVisible = displays.some((d) => {
    const wa = d.workArea;
    const overlapW = Math.min(b.x + width, wa.x + wa.width) - Math.max(b.x, wa.x);
    const overlapH = Math.min(b.y + height, wa.y + wa.height) - Math.max(b.y, wa.y);
    return overlapW >= 120 && overlapH >= 80;
  });
  if (!isVisible) {
    return getDefaultCornerBounds();
  }
  return { x: Math.round(b.x), y: Math.round(b.y), width, height };
}

function createOverlay() {
  const bounds = config.overlay.cameraMode
    ? getCameraBounds()
    : ensureVisibleOverlayBounds(config.overlay.bounds);
  if (!config.overlay.cameraMode) {
    config.overlay.bounds = bounds;
  }

  const win = new electron.BrowserWindow({
    ...bounds,
    minWidth: 320,
    minHeight: 150,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    alwaysOnTop: true,
    skipTaskbar: true,
    resizable: true,
    movable: true,
    focusable: false,
    hasShadow: false,
    title: "AI Sufler — Підказки",
    webPreferences: {
      preload: preloadPath,
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false
    }
  });

  win.setAlwaysOnTop(true, "screen-saver");
  win.setContentProtection(!!config.overlay.protect);
  if (state.clickThrough) {
    win.setIgnoreMouseEvents(true, { forward: true });
  }
  win.loadFile(path.join(__dirname, "overlay.html"));

  const saveBounds = () => {
    if (!win.isDestroyed() && !config.overlay.cameraMode) {
      config.overlay.bounds = win.getBounds();
      saveConfig(config);
    }
  };
  win.on("moved", saveBounds);
  win.on("resized", saveBounds);
  return win;
}

function toggleCameraMode() {
  if (!overlayWin || overlayWin.isDestroyed()) overlayWin = createOverlay();
  config.overlay.cameraMode = !config.overlay.cameraMode;
  if (config.overlay.cameraMode) {
    config.overlay.savedCornerBounds = ensureVisibleOverlayBounds(overlayWin.getBounds());
    overlayWin.setBounds(getCameraBounds());
  } else {
    const target = ensureVisibleOverlayBounds(config.overlay.savedCornerBounds || config.overlay.bounds);
    config.overlay.bounds = target;
    config.overlay.savedCornerBounds = target;
    overlayWin.setBounds(target);
  }
  overlayWin.setAlwaysOnTop(true, "screen-saver");
  overlayWin.showInactive();
  saveConfig(config);
  broadcastState();
}

function toggleClickThrough(forceVal) {
  state.clickThrough = typeof forceVal === "boolean" ? forceVal : !state.clickThrough;
  if (overlayWin && !overlayWin.isDestroyed()) {
    if (state.clickThrough) {
      overlayWin.setIgnoreMouseEvents(true, { forward: true });
    } else {
      overlayWin.setIgnoreMouseEvents(false);
    }
  }
  refreshTrayMenu();
  broadcastState();
}

function toggleFramelessGhost(forceVal) {
  config.overlay.framelessGhost = typeof forceVal === "boolean" ? forceVal : !config.overlay.framelessGhost;
  saveConfig(config);
  refreshTrayMenu();
  broadcastState();
  return config.overlay.framelessGhost;
}

function toggleProtect(forceVal) {
  config.overlay.protect = typeof forceVal === "boolean" ? forceVal : !config.overlay.protect;
  const on = !!config.overlay.protect;
  if (dashboardWin && !dashboardWin.isDestroyed()) dashboardWin.setContentProtection(on);
  if (overlayWin && !overlayWin.isDestroyed()) overlayWin.setContentProtection(on);
  if (pickerWin && !pickerWin.isDestroyed()) pickerWin.setContentProtection(on);
  state.status.protection = on
    ? { state: "ok", label: "Невидимий для Zoom/Meet/Discord/OBS" }
    : { state: "warn", label: "Видимий на демонстрації екрана" };
  saveConfig(config);
  refreshTrayMenu();
  broadcastState();
  return on;
}

function toggleVoiceFollow(forceVal) {
  config.overlay.voiceFollow = typeof forceVal === "boolean" ? forceVal : !config.overlay.voiceFollow;
  saveConfig(config);
  refreshTrayMenu();
  broadcastState();
  return config.overlay.voiceFollow;
}

function panicHideAll() {
  // 1ms Panic Button: immediately hide all windows and pause audio/LLM
  if (overlayWin && !overlayWin.isDestroyed()) overlayWin.hide();
  if (dashboardWin && !dashboardWin.isDestroyed()) dashboardWin.hide();
  if (pickerWin && !pickerWin.isDestroyed()) pickerWin.close();
  clearPendingQuestion();
  if (currentAbort) {
    currentAbort.abort();
    currentAbort = null;
  }
  if (state.listening) {
    state.listening = false;
    dashboardWin?.webContents.send("sufler:capture", { action: "stop" });
  }
  refreshTrayMenu();
  broadcastState();
}

// Instant Full-Screen Capture (Ctrl+Alt+S / 📸 button) — no manual region selection
async function beginScreenCapture(mode = "solve") {
  const effectiveMode = typeof mode === "string" ? mode : "solve";
  const cursor = electron.screen.getCursorScreenPoint();
  const display = electron.screen.getDisplayNearestPoint(cursor);
  const overlayVisible = !!(overlayWin && !overlayWin.isDestroyed() && overlayWin.isVisible());
  const isProtected = !!config.overlay.protect;

  if (overlayVisible && !isProtected) {
    overlayWin.hide();
    await new Promise((r) => setTimeout(r, 60));
  }

  try {
    const thumbSize = {
      width: Math.round(display.size.width * display.scaleFactor),
      height: Math.round(display.size.height * display.scaleFactor)
    };
    const sources = await electron.desktopCapturer.getSources({
      types: ["screen"],
      thumbnailSize: thumbSize
    });
    const src = sources.find((s) => s.display_id === String(display.id)) || sources[0];
    if (!src) throw new Error("Не вдалося зробити знімок екрана");

    let img = src.thumbnail;
    const { width } = img.getSize();
    if (width > 1600) {
      img = img.resize({ width: 1600, quality: "good" });
    }
    const base64 = img.toJPEG(85).toString("base64");

    if (!overlayWin || overlayWin.isDestroyed()) overlayWin = createOverlay();
    overlayWin.showInactive();

    const labelMap = {
      solve: "📸 [Знімок екрана] Вирішення тесту / питання",
      code: "📸 [Знімок екрана] Розв'язок коду",
      deep: "📸 [Знімок екрана] Детальний розбір"
    };
    triggerAnswer(labelMap[effectiveMode] || labelMap.solve, "screen", effectiveMode === "deep" ? "deep" : "quick", {
      imageBase64: base64,
      screenMode: effectiveMode
    });
  } catch (e) {
    if (overlayVisible && !isProtected) overlayWin?.showInactive();
    console.error("Screen capture error:", e);
  }
}

function toggleListening() {
  state.listening = !state.listening;
  if (state.listening) {
    if (!currentSession) startNewSessionRecord();
    if (cloudAsrAvailable()) {
      state.status.asr = { state: "ok", label: "Groq Whisper · хмара (готовий)" };
    } else {
      whisper.ensure();
    }
    dashboardWin?.webContents.send("sufler:capture", { action: "start" });
    if (!overlayWin || overlayWin.isDestroyed()) overlayWin = createOverlay();
    overlayWin.showInactive();
  } else {
    dashboardWin?.webContents.send("sufler:capture", { action: "stop" });
    clearPendingQuestion();
    state.status.mic = { state: "off", label: "Пауза" };
    state.status.system = { state: "off", label: "Пауза" };
    state.levels = { user: 0, remote: 0 };
  }
  refreshTrayMenu();
  broadcastState();
}

function answerLastUtterance(kind = "quick") {
  const lastRemote = [...state.transcript].reverse().find((t) => t.source === "remote");
  const lastAny = state.transcript[state.transcript.length - 1];
  const targetText = state.partial.remote || lastRemote?.text || lastAny?.text || state.activeQuestion?.text;
  if (targetText) {
    triggerAnswer(targetText, lastRemote ? "remote" : "user", kind);
  }
}

function toggleOverlayWindow() {
  if (!overlayWin || overlayWin.isDestroyed()) {
    overlayWin = createOverlay();
    overlayWin.showInactive();
    return;
  }
  if (overlayWin.isVisible()) {
    overlayWin.hide();
  } else {
    const safe = config.overlay.cameraMode ? getCameraBounds() : ensureVisibleOverlayBounds(overlayWin.getBounds());
    overlayWin.setBounds(safe);
    overlayWin.setAlwaysOnTop(true, "screen-saver");
    overlayWin.showInactive();
  }
}

// ---------------------------------------------------------------------------
// Clipboard mode: copy a test question (Ctrl+C) -> instant answer
// ---------------------------------------------------------------------------
let clipboardTimer = null;
let lastClipboardText = "";

function applyClipboardWatcher() {
  if (clipboardTimer) {
    clearInterval(clipboardTimer);
    clipboardTimer = null;
  }
  if (!config.clipboardMode) return;
  try { lastClipboardText = electron.clipboard.readText() || ""; } catch {}
  clipboardTimer = setInterval(() => {
    let t = "";
    try { t = electron.clipboard.readText() || ""; } catch { return; }
    if (!t || t === lastClipboardText) return;
    lastClipboardText = t;
    if (dashboardWin && !dashboardWin.isDestroyed() && dashboardWin.isFocused()) return; // do not answer our own text
    const trimmed = t.trim();
    if (trimmed.length < 8 || trimmed.length > 6000) return;
    if (/^https?:/i.test(trimmed) && !/\s/.test(trimmed)) return;
    const flat = trimmed.replace(/\s+/g, " ");
    const display = `📋 ${flat.slice(0, 160)}${flat.length > 160 ? "…" : ""}`;
    if (!overlayWin || overlayWin.isDestroyed()) overlayWin = createOverlay();
    overlayWin.showInactive();
    triggerAnswer(trimmed, "clipboard", "test", { displayText: display });
  }, 450);
}

function toggleClipboardMode() {
  config.clipboardMode = !config.clipboardMode;
  saveConfig(config);
  applyClipboardWatcher();
  refreshTrayMenu();
  broadcastState();
}

// ---------------------------------------------------------------------------
// Trainer: rehearse the defense with a strict teacher based on the report
// ---------------------------------------------------------------------------
async function callLlmOnce(systemPrompt, userPrompt, maxTokens = 800, timeoutMs = 30000) {
  const run = async (cfg) => {
    let out = "";
    await streamFromSingleProvider(
      cfg,
      { systemPrompt, userPrompt, imageBase64: null, maxTokens },
      { onFirstToken: () => {}, onChunk: (c) => { out += c; } },
      AbortSignal.timeout(timeoutMs)
    );
    return out;
  };
  try {
    return await run({ provider: config.provider, apiKey: config.apiKey, model: config.model, customBaseUrl: config.customBaseUrl });
  } catch (e) {
    if (canUseFallback()) return await run(config.fallback);
    throw e;
  }
}

function extractJsonBlock(raw, open) {
  const close = open === "[" ? "]" : "}";
  const s = String(raw).indexOf(open);
  const e = String(raw).lastIndexOf(close);
  if (s < 0 || e <= s) throw new Error("ШІ повернув відповідь не у форматі JSON — спробуйте ще раз");
  return JSON.parse(String(raw).slice(s, e + 1));
}

async function trainerStart(count = 5) {
  const prof = getActiveProfile();
  if (!(prof?.chunks || []).length) {
    state.trainer = { status: "error", questions: [], index: 0, results: [], awaitingVoice: false, error: "Спочатку завантажте звіт лабораторної у вкладці «Звіт та Захист».", lastResult: null };
    broadcastState();
    return;
  }
  state.trainer = { status: "generating", questions: [], index: 0, results: [], awaitingVoice: false, error: null, lastResult: null };
  broadcastState();
  try {
    const { knowledgeBlock } = buildReportKnowledgeContext(prof, "хід роботи висновки контрольні питання", { fullMode: true });
    const system = `Ти — вимогливий, але справедливий викладач, який приймає захист лабораторної роботи. Склади ${count} реальних питань, які ти задав би студенту САМЕ по його звіту (його цифри, команди, рисунки, висновки, плюс 1–2 контрольні питання з теорії теми). Поверни ТІЛЬКИ JSON-масив з ${count} об'єктів виду {\"q\":\"питання\",\"ideal\":\"еталонна коротка відповідь 1–3 речення по цьому звіту\",\"ref\":\"Сторінка X, Рисунок Y або порожній рядок\"}. Українською, без markdown.${knowledgeBlock}`;
    const raw = await callLlmOnce(system, "Склади питання для репетиції захисту.", 1800);
    const arr = extractJsonBlock(raw, "[");
    const questions = arr
      .filter((x) => x && x.q)
      .slice(0, count)
      .map((x) => ({ q: String(x.q), ideal: String(x.ideal || ""), ref: String(x.ref || "") }));
    if (!questions.length) throw new Error("ШІ не згенерував питань");
    state.trainer = { status: "asking", questions, index: 0, results: [], awaitingVoice: false, error: null, lastResult: null };
  } catch (e) {
    state.trainer = { status: "error", questions: [], index: 0, results: [], awaitingVoice: false, error: e.message || String(e), lastResult: null };
  }
  broadcastState();
}

async function evaluateTrainerAnswer(answerText) {
  const t = state.trainer;
  const q = t.questions[t.index];
  if (!q) return;
  t.status = "evaluating";
  t.awaitingVoice = false;
  t.error = null;
  broadcastState();
  try {
    const prof = getActiveProfile();
    const { knowledgeBlock } = buildReportKnowledgeContext(prof, q.q);
    const system = `Ти — викладач, що оцінює усну відповідь студента на захисті лабораторної. Оціни відповідь ЛИШЕ відносно його звіту (нижче) та загальноприйнятих правильних знань. Поверни ТІЛЬКИ JSON-об'єкт: {\"score\": число від 0 до 10, \"verdict\": \"1 речення — чи правильно\", \"missing\": \"чого бракувало або що неточно (або порожній рядок)\", \"better\": \"як краще сказати вголос, 1–2 речення простими словами\"}. Українською, без markdown.${knowledgeBlock}`;
    const raw = await callLlmOnce(system, `Питання: ${q.q}\nЕталон: ${q.ideal}\nВідповідь студента: ${answerText}`, 700);
    const j = extractJsonBlock(raw, "{");
    const result = {
      q: q.q,
      answer: answerText,
      ideal: q.ideal,
      ref: q.ref,
      score: Math.max(0, Math.min(10, Math.round(Number(j.score) || 0))),
      verdict: String(j.verdict || ""),
      missing: String(j.missing || ""),
      better: String(j.better || "")
    };
    t.results.push(result);
    t.lastResult = result;
    t.status = "result";
  } catch (e) {
    t.status = "asking";
    t.error = e.message || String(e);
  }
  broadcastState();
}

function trainerNext() {
  const t = state.trainer;
  t.index += 1;
  t.lastResult = null;
  t.error = null;
  t.awaitingVoice = false;
  t.status = t.index >= t.questions.length ? "done" : "asking";
  broadcastState();
}

async function showDefenseIntroOnOverlay() {
  const prof = getActiveProfile();
  if (!overlayWin || overlayWin.isDestroyed()) overlayWin = createOverlay();
  overlayWin.showInactive();

  if (prof?.defensePack?.introSpeech) {
    archiveCurrentAnswerIfDone();
    state.activeQuestion = {
      id: crypto.randomUUID(),
      text: "🎓 Вступна промова захисту (Що я робив у лабораторній)",
      source: "manual",
      time: new Date().toLocaleTimeString("uk-UA", { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    };
    state.answer = {
      status: "done",
      kind: "intro",
      text: prof.defensePack.introSpeech,
      model: "Готова шпаргалка звіту",
      firstTokenMs: 0,
      latencyMs: 0,
      error: null
    };
    broadcastState();
    return;
  }

  // Generate live if not yet generated
  triggerAnswer("Коротко розкажи від мого імені вступну промову для захисту цієї лабораторної роботи: яка тема, мета, мій варіант і що саме я виконав по сторінках та рисунках звіту, і який висновок.", "manual", "quick");
}

function simplifyCurrentAnswer() {
  const qText = state.activeQuestion?.text || state.transcript[state.transcript.length - 1]?.text;
  if (!qText) return;
  triggerAnswer(qText, "manual", "simplify");
}

function registerHotkeys() {
  electron.globalShortcut.unregisterAll();
  const s = config.shortcuts;
  const bind = (accel, fn) => {
    if (!accel) return;
    try { electron.globalShortcut.register(accel, fn); } catch {}
  };
  bind(s.toggleOverlay, toggleOverlayWindow);
  bind(s.toggleListen, toggleListening);
  bind(s.answerNow, () => answerLastUtterance("quick"));
  bind(s.deepAnswer, () => {
    if (state.activeQuestion) triggerAnswer(state.activeQuestion.text, state.activeQuestion.source, "deep");
    else answerLastUtterance("deep");
  });
  bind(s.defenseIntro || "Control+Alt+D", () => showDefenseIntroOnOverlay());
  bind(s.autoScroll || "Control+Alt+P", () => overlayWin?.webContents.send("sufler:autoscroll", "toggle"));
  bind(s.clipboardToggle || "Control+Alt+C", () => toggleClipboardMode());
  bind(s.simplifyAnswer || "Control+Alt+Q", () => simplifyCurrentAnswer());
  bind(s.snapScreen || "Control+Alt+S", beginScreenCapture);
  bind(s.clickThrough || "Control+Alt+X", () => toggleClickThrough());
  bind(s.toggleGhostFrame || "Control+Alt+G", () => toggleFramelessGhost());
  bind(s.panic || "Control+Alt+Backspace", panicHideAll);
  bind(s.clearBoard, () => {
    if (currentAbort) currentAbort.abort();
    archiveCurrentAnswerIfDone();
    state.activeQuestion = null;
    state.answer = { status: "idle", kind: "quick", text: "", model: "", firstTokenMs: null, latencyMs: null, error: null };
    broadcastState();
  });
  bind(s.scrollUp, () => overlayWin?.webContents.send("sufler:scroll", -1));
  bind(s.scrollDown, () => overlayWin?.webContents.send("sufler:scroll", 1));
}

function createTrayIcon() {
  const width = 32, height = 32;
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width * 4 + 1)] = 0;
    for (let x = 0; x < width; x++) {
      const o = y * (width * 4 + 1) + 1 + x * 4;
      if (Math.hypot(x - 16, y - 16) <= 14) {
        raw[o] = 16; raw[o + 1] = 185; raw[o + 2] = 129; raw[o + 3] = 255;
      }
    }
  }
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (const b of buf) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const mkChunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type, "ascii"), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
    return Buffer.concat([len, td, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4); ihdr[8] = 8; ihdr[9] = 6;
  const png = Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    mkChunk("IHDR", ihdr),
    mkChunk("IDAT", zlib.deflateSync(raw)),
    mkChunk("IEND", Buffer.alloc(0))
  ]);
  return electron.nativeImage.createFromBuffer(png);
}

function refreshTrayMenu() {
  if (!tray) return;
  tray.setContextMenu(electron.Menu.buildFromTemplate([
    { label: "Відкрити панель керування", click: () => { dashboardWin.show(); dashboardWin.focus(); } },
    { label: state.listening ? "⏸ Пауза прослуховування (Ctrl+Alt+L)" : "▶ Почати слухати (Ctrl+Alt+L)", click: toggleListening },
    { label: "📸 Відповідь по скріншоту (Ctrl+Alt+S)", click: beginScreenCapture },
    { label: state.clickThrough ? "🔓 Вимкнути Клік-наскрізь (Ctrl+Alt+X)" : "🖱️ Увімкнути Клік-наскрізь (Ctrl+Alt+X)", click: () => toggleClickThrough() },
    { label: config.overlay.protect ? "🛡️ Невидимий на демці: УВІМК" : "👁️ Невидимий на демці: ВИМК (видно всім)", click: () => toggleProtect() },
    { label: config.overlay.framelessGhost ? "👻 Вимкнути режим «Привид» (Ctrl+Alt+G)" : "👻 Режим «Привид» без рамки (Ctrl+Alt+G)", click: () => toggleFramelessGhost() },
    { label: config.overlay.voiceFollow ? "🎯 Слідкувати за голосом: УВІМК" : "🎯 Слідкувати за голосом: ВИМК", click: () => toggleVoiceFollow() },
    { label: "🎯 Оверлей під веб-камеру / в куток", click: toggleCameraMode },
    { label: config.clipboardMode ? "📋 Вимкнути авто-відповідь на Ctrl+C (Ctrl+Alt+C)" : "📋 Увімкнути авто-відповідь на Ctrl+C (Ctrl+Alt+C)", click: () => toggleClipboardMode() },
    { label: "Показати / Сховати оверлей (Ctrl+Alt+H)", click: toggleOverlayWindow },
    { label: "🚨 Паніка: сховати все і пауза (Ctrl+Alt+Backspace)", click: panicHideAll },
    { type: "separator" },
    { label: "Вихід", click: () => { quitting = true; electron.app.quit(); } }
  ]));
}

// ============================================================================
// Auto-Update Checker (GitHub Releases)
// ============================================================================
const APP_VERSION = (() => {
  try { return JSON.parse(fs.readFileSync(path.join(PROJECT_DIR, "package.json"), "utf8")).version || "1.1.0"; }
  catch { return "1.1.0"; }
})();
const GITHUB_RELEASES_API = "https://api.github.com/repos/Denyysss/sufler/releases/latest";
let updateInfo = null;

function compareSemver(a, b) {
  const pa = String(a || "0").replace(/^v/i, "").split(".").map((n) => parseInt(n, 10) || 0);
  const pb = String(b || "0").replace(/^v/i, "").split(".").map((n) => parseInt(n, 10) || 0);
  for (let i = 0; i < 3; i++) {
    if ((pa[i] || 0) !== (pb[i] || 0)) return (pa[i] || 0) - (pb[i] || 0);
  }
  return 0;
}

async function checkForUpdates() {
  try {
    const r = await fetch(GITHUB_RELEASES_API, {
      headers: { "User-Agent": `AI-Sufler/${APP_VERSION}`, "Accept": "application/vnd.github+json" },
      signal: AbortSignal.timeout(5000)
    });
    if (!r.ok) return null;
    const j = await r.json();
    const latestTag = String(j.tag_name || "").trim();
    if (latestTag && compareSemver(latestTag, APP_VERSION) > 0) {
      updateInfo = {
        version: latestTag.replace(/^v/i, ""),
        tag: latestTag,
        current: APP_VERSION,
        url: j.html_url || "https://github.com/Denyysss/sufler/releases/latest",
        name: j.name || latestTag
      };
      state.updateInfo = updateInfo;
      broadcastState();
      return updateInfo;
    }
    return null;
  } catch {
    return null;
  }
}

// App lifecycle
electron.app.whenReady().then(() => {
  config = tryImportCopilotSecret(config);
  loadProfiles();
  startNewSessionRecord();

  electron.session.defaultSession.setPermissionRequestHandler((_wc, permission, cb) => {
    cb(permission === "media" || permission === "display-capture" || permission === "clipboard-sanitized-write");
  });
  electron.session.defaultSession.setDisplayMediaRequestHandler((_req, cb) => {
    electron.desktopCapturer.getSources({ types: ["screen"] }).then((sources) => {
      cb(sources[0] ? { video: sources[0], audio: "loopback" } : {});
    });
  }, { useSystemPicker: false });

  whisper = new WhisperEngine((st) => {
    state.status.asr = st;
    broadcastState();
  });
  if (cloudAsrAvailable()) {
    state.status.asr = { state: "ok", label: "Groq Whisper · хмара (готовий)" };
  } else {
    whisper.ensure();
  }

  dashboardWin = createDashboard();
  overlayWin = createOverlay();
  overlayWin.showInactive();

  registerHotkeys();
  applyClipboardWatcher();
  setTimeout(() => { checkForUpdates().catch(() => {}); }, 2500);

  const icon = createTrayIcon();
  tray = new electron.Tray(icon.resize({ width: 16, height: 16 }));
  tray.setToolTip("AI Sufler Pro");
  tray.on("click", () => {
    dashboardWin.show();
    dashboardWin.focus();
  });
  refreshTrayMenu();
});

// ============================================================================
// IPC Handlers
// ============================================================================
electron.ipcMain.handle("sufler:getState", () => {
  const prof = getActiveProfile();
  return {
    state,
    config: safeConfig(),
    profiles: summarizeProfiles(),
    activeProfileId: prof?.id,
    knowledge: prof?.chunks || []
  };
});

electron.ipcMain.handle("sufler:toggleListen", () => {
  toggleListening();
  return state.listening;
});

electron.ipcMain.handle("sufler:restartAudio", async () => {
  await whisper.restart("Перезапуск Whisper та аудіо...");
  if (!state.listening) {
    state.listening = true;
    if (!overlayWin || overlayWin.isDestroyed()) overlayWin = createOverlay();
    overlayWin.showInactive();
  }
  dashboardWin?.webContents.send("sufler:capture", { action: "start" });
  broadcastState();
  return true;
});

electron.ipcMain.handle("sufler:toggleOverlay", () => toggleOverlayWindow());
electron.ipcMain.handle("sufler:toggleCameraMode", () => toggleCameraMode());
electron.ipcMain.handle("sufler:toggleClickThrough", (_e, val) => toggleClickThrough(val));
electron.ipcMain.handle("sufler:toggleFramelessGhost", (_e, val) => toggleFramelessGhost(val));
electron.ipcMain.handle("sufler:toggleProtect", (_e, val) => toggleProtect(val));
electron.ipcMain.handle("sufler:toggleVoiceFollow", (_e, val) => toggleVoiceFollow(val));
electron.ipcMain.handle("sufler:panic", () => panicHideAll());

electron.ipcMain.on("sufler:overlay-mouse-ignore", (_e, ignore) => {
  if (!state.clickThrough || !overlayWin || overlayWin.isDestroyed()) return;
  if (ignore) overlayWin.setIgnoreMouseEvents(true, { forward: true });
  else overlayWin.setIgnoreMouseEvents(false);
});

// Smooth DPI-safe drag & resize for focusable:false transparent overlay on Windows
let overlayDragState = null;
electron.ipcMain.on("sufler:overlay-drag", (_e, m) => {
  if (!overlayWin || overlayWin.isDestroyed() || !m) return;
  if (m.action === "start") {
    const cur = electron.screen.getCursorScreenPoint();
    const b = overlayWin.getBounds();
    overlayDragState = {
      mode: m.mode === "resize" ? "resize" : "move",
      startCurX: cur.x,
      startCurY: cur.y,
      startBounds: { ...b }
    };
  } else if (m.action === "move" && overlayDragState) {
    const cur = electron.screen.getCursorScreenPoint();
    const dx = cur.x - overlayDragState.startCurX;
    const dy = cur.y - overlayDragState.startCurY;
    const sb = overlayDragState.startBounds;
    if (overlayDragState.mode === "resize") {
      overlayWin.setBounds({
        x: sb.x,
        y: sb.y,
        width: Math.max(320, Math.min(1400, sb.width + dx)),
        height: Math.max(150, Math.min(1000, sb.height + dy))
      });
    } else {
      overlayWin.setBounds({
        x: sb.x + dx,
        y: sb.y + dy,
        width: sb.width,
        height: sb.height
      });
    }
  } else if (m.action === "end") {
    if (overlayDragState) {
      const b = overlayWin.getBounds();
      overlayDragState = null;
      const wasCamera = !!config.overlay.cameraMode;
      config.overlay.cameraMode = false;
      config.overlay.bounds = b;
      config.overlay.savedCornerBounds = b;
      saveConfig(config);
      if (wasCamera) broadcastState();
    }
  }
});

electron.ipcMain.handle("sufler:adjustFont", (_e, delta) => {
  const next = Math.max(0.75, Math.min(1.6, Number(((config.overlay.fontScale || 1) + delta).toFixed(2))));
  config.overlay.fontScale = next;
  saveConfig(config);
  broadcastState();
  return next;
});

// Screen Capture IPC
electron.ipcMain.handle("sufler:beginScreen", () => beginScreenCapture());
electron.ipcMain.handle("sufler:cancelScreen", () => {
  pickerWin?.close();
});
electron.ipcMain.handle("sufler:submitScreen", (_e, { base64, mode }) => {
  pickerWin?.close();
  if (!base64) return;
  if (!overlayWin || overlayWin.isDestroyed()) overlayWin = createOverlay();
  overlayWin.showInactive();

  const labelMap = {
    solve: "📸 [Знімок екрана] Вирішення тесту / питання",
    code: "📸 [Знімок екрана] Розв'язок коду",
    deep: "📸 [Знімок екрана] Детальний розбір"
  };
  triggerAnswer(labelMap[mode] || labelMap.solve, "screen", mode === "deep" ? "deep" : "quick", {
    imageBase64: base64,
    screenMode: mode || "solve"
  });
});

// Manual & Hotkey Ask
electron.ipcMain.handle("sufler:ask", (_e, { text, kind }) => {
  triggerAnswer(text, "manual", kind || "quick");
});

electron.ipcMain.handle("sufler:answerNow", (_e, kind) => {
  if (kind === "simplify") {
    simplifyCurrentAnswer();
    return;
  }
  answerLastUtterance(kind || "quick");
});

electron.ipcMain.handle("sufler:showDefenseIntro", () => showDefenseIntroOnOverlay());

electron.ipcMain.handle("sufler:toggleClipboard", () => {
  toggleClipboardMode();
  return config.clipboardMode;
});

electron.ipcMain.handle("sufler:getFigure", (_e, id) => figureCache.get(id) || null);

// Trainer IPC
electron.ipcMain.handle("sufler:trainerStart", () => trainerStart(5));
electron.ipcMain.handle("sufler:trainerAnswer", async (_e, { text }) => {
  const v = String(text || "").trim();
  if (v.length < 2) throw new Error("Напишіть або скажіть відповідь");
  await evaluateTrainerAnswer(v);
});
electron.ipcMain.handle("sufler:trainerVoice", () => {
  if (state.trainer.status !== "asking") return;
  state.trainer.awaitingVoice = true;
  state.trainer.error = null;
  if (!state.listening) toggleListening();
  broadcastState();
});
electron.ipcMain.handle("sufler:trainerCancelVoice", () => {
  state.trainer.awaitingVoice = false;
  broadcastState();
});
electron.ipcMain.handle("sufler:trainerNext", () => trainerNext());
electron.ipcMain.handle("sufler:trainerSkip", () => {
  const t = state.trainer;
  const q = t.questions[t.index];
  if (q) t.results.push({ q: q.q, answer: "(пропущено)", ideal: q.ideal, ref: q.ref, score: 0, verdict: "Питання пропущено", missing: "", better: q.ideal });
  trainerNext();
});
electron.ipcMain.handle("sufler:trainerReset", () => {
  state.trainer = { status: "idle", questions: [], index: 0, results: [], awaitingVoice: false, error: null, lastResult: null };
  broadcastState();
});

electron.ipcMain.handle("sufler:generateDefensePack", async () => {
  const prof = getActiveProfile();
  const pack = await generateDefensePackForProfile(prof);
  return { defensePack: pack, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:clearBoard", () => {
  if (currentAbort) currentAbort.abort();
  archiveCurrentAnswerIfDone();
  state.activeQuestion = null;
  state.answer = { status: "idle", kind: "quick", text: "", model: "", firstTokenMs: null, latencyMs: null, error: null };
  broadcastState();
});

electron.ipcMain.handle("sufler:clearTranscript", () => {
  archiveCurrentAnswerIfDone();
  persistCurrentSession();
  startNewSessionRecord();
  state.transcript = [];
  state.history = [];
  state.activeQuestion = null;
  state.answer = { status: "idle", kind: "quick", text: "", model: "", firstTokenMs: null, latencyMs: null, error: null };
  broadcastState();
});

// Settings & Provider Test
electron.ipcMain.handle("sufler:updateConfig", (_e, patch) => {
  const prevProtect = config.overlay.protect;
  if (patch.apiKey !== undefined && patch.apiKey.trim() === "") {
    delete patch.apiKey;
  }
  let nextFallback = { ...config.fallback };
  if (patch.fallback) {
    const fbPatch = { ...patch.fallback };
    if (fbPatch.apiKey !== undefined && fbPatch.apiKey.trim() === "") {
      delete fbPatch.apiKey;
    }
    nextFallback = { ...nextFallback, ...fbPatch };
    delete patch.fallback;
  }

  config = {
    ...config,
    ...patch,
    fallback: nextFallback,
    overlay: { ...config.overlay, ...(patch.overlay || {}) },
    shortcuts: { ...config.shortcuts, ...(patch.shortcuts || {}) }
  };
  saveConfig(config);

  if (config.overlay.protect !== prevProtect) {
    dashboardWin?.setContentProtection(!!config.overlay.protect);
    overlayWin?.setContentProtection(!!config.overlay.protect);
    state.status.protection = config.overlay.protect
      ? { state: "ok", label: "Невидимий для Zoom/Meet" }
      : { state: "warn", label: "Видимий на записі екрана" };
  }
  registerHotkeys();
  applyClipboardWatcher();
  refreshTrayMenu();
  broadcastState();
  return safeConfig();
});

electron.ipcMain.handle("sufler:testProvider", async (_e, { which, tempConfig }) => {
  const rawTarget = which === "fallback"
    ? {
        provider: tempConfig?.provider || config.fallback.provider,
        model: tempConfig?.model || config.fallback.model,
        apiKey: sanitizeApiKey(tempConfig?.apiKey) || config.fallback.apiKey,
        customBaseUrl: tempConfig?.customBaseUrl || config.fallback.customBaseUrl
      }
    : {
        provider: tempConfig?.provider || config.provider,
        model: tempConfig?.model || config.model,
        apiKey: sanitizeApiKey(tempConfig?.apiKey) || config.apiKey,
        customBaseUrl: tempConfig?.customBaseUrl || config.customBaseUrl
      };

  const norm = normalizeProviderAndModel(rawTarget.provider, rawTarget.model, rawTarget.apiKey);
  const target = { ...rawTarget, ...norm };

  const t0 = Date.now();
  let reply = "";
  const usedModel = await streamFromSingleProvider(
    target,
    {
      systemPrompt: "Reply concisely.",
      userPrompt: "Напиши одне слово: ГОТОВО",
      imageBase64: null,
      maxTokens: 32
    },
    {
      onFirstToken: () => {},
      onChunk: (c) => { reply += c; }
    },
    AbortSignal.timeout(12000)
  );

  // Auto-save working configuration immediately upon successful test!
  if (which === "fallback") {
    config.fallback = {
      ...config.fallback,
      enabled: true,
      provider: target.provider,
      model: usedModel || target.model,
      apiKey: target.apiKey
    };
  } else {
    config.provider = target.provider;
    config.model = usedModel || target.model;
    config.apiKey = target.apiKey;
  }
  saveConfig(config);
  broadcastState();

  return {
    ok: true,
    ms: Date.now() - t0,
    provider: target.provider,
    model: usedModel,
    sample: reply.trim().slice(0, 40),
    updatedConfig: safeConfig()
  };
});

// Profiles & Documents Management
electron.ipcMain.handle("sufler:selectProfile", (_e, profileId) => {
  if (profiles.some((p) => p.id === profileId)) {
    config.activeProfileId = profileId;
    saveConfig(config);
    broadcastState();
  }
  const prof = getActiveProfile();
  return { activeProfileId: prof.id, knowledge: prof.chunks || [], profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:saveProfile", (_e, pData) => {
  let prof = profiles.find((p) => p.id === pData.id);
  if (!prof) {
    prof = {
      id: pData.id || `prof-${crypto.randomUUID().slice(0, 8)}`,
      name: pData.name || "Новий профіль",
      answerLang: pData.answerLang || "uk",
      rolePrompt: pData.rolePrompt || DEFAULT_CONFIG.customRolePrompt,
      vocabulary: pData.vocabulary || DEFAULT_CONFIG.vocabulary,
      chunks: []
    };
    profiles.push(prof);
  } else {
    if (pData.name !== undefined) prof.name = pData.name;
    if (pData.answerLang !== undefined) prof.answerLang = pData.answerLang;
    if (pData.rolePrompt !== undefined) prof.rolePrompt = pData.rolePrompt;
    if (pData.vocabulary !== undefined) prof.vocabulary = pData.vocabulary;
  }
  config.activeProfileId = prof.id;
  saveProfiles();
  saveConfig(config);
  broadcastState();
  return { activeProfileId: prof.id, knowledge: prof.chunks, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:deleteProfile", (_e, profileId) => {
  if (profiles.length <= 1) throw new Error("Не можна видалити єдиний профіль");
  profiles = profiles.filter((p) => p.id !== profileId);
  if (config.activeProfileId === profileId) {
    config.activeProfileId = profiles[0].id;
    saveConfig(config);
  }
  saveProfiles();
  broadcastState();
  const prof = getActiveProfile();
  return { activeProfileId: prof.id, knowledge: prof.chunks, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:importFilesDialog", async (_e, opts) => {
  const docRole = opts?.role === "theory" ? "theory" : "report";
  const r = await electron.dialog.showOpenDialog(dashboardWin, {
    title: docRole === "theory" ? "Завантажити методички або лекції" : "Завантажити звіт лабораторної роботи",
    properties: ["openFile", "multiSelections"],
    filters: [{ name: "Документи (DOCX, PDF, TXT, MD)", extensions: ["docx", "pdf", "txt", "md", "markdown", "py", "js", "ts"] }]
  });
  if (r.canceled || !r.filePaths?.length) return null;

  const prof = getActiveProfile();
  if (!prof.reportMaps) prof.reportMaps = {};
  if (!prof.reportImages) prof.reportImages = {};
  if (!prof.folderMeta) prof.folderMeta = {};
  const imported = [];

  for (const fp of r.filePaths) {
    const name = path.basename(fp);
    const buf = fs.readFileSync(fp);
    // If subject has a linked folder, also save a copy into the proper subfolder so Windows folder stays synced!
    if (prof.folderPath && fs.existsSync(prof.folderPath)) {
      try {
        const sub = path.join(prof.folderPath, docRole === "theory" ? "Лекції та Методички" : "Звіти");
        fs.mkdirSync(sub, { recursive: true });
        const dest = path.join(sub, name);
        if (path.resolve(fp) !== path.resolve(dest)) fs.writeFileSync(dest, buf);
        prof.folderMeta[name] = { mtimeMs: Math.round(fs.statSync(dest).mtimeMs), docRole };
      } catch {}
    }

    const { chunks: newChunks, reportMap, pagesCount, imagesCount, images: reportImgs } = await indexStructuredDocument(name, buf, fp, docRole);
    if (newChunks.length) {
      prof.chunks = [...newChunks, ...(prof.chunks || []).filter((c) => c.docName !== name)];
      if (reportMap) prof.reportMaps[name] = reportMap;
      if (docRole === "report") {
        prof.reportImages[name] = reportImgs || [];
        prof.activeReportDoc = name;
      }
      imported.push({ name, role: docRole, chunks: newChunks.length, pages: pagesCount, images: imagesCount });
    }
  }
  prof.autoVocabulary = extractAutoTermsFromChunks(prof.chunks);
  saveProfiles();
  broadcastState();
  if (docRole === "report") {
    generateDefensePackForProfile(prof).catch((e) => console.warn("Auto defense pack skipped:", e));
  }
  return { imported, knowledge: prof.chunks, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:importFileBytes", async (_e, { name, bytes, role }) => {
  const docRole = role === "theory" ? "theory" : "report";
  const prof = getActiveProfile();
  if (!prof.reportMaps) prof.reportMaps = {};
  if (!prof.reportImages) prof.reportImages = {};
  if (!prof.folderMeta) prof.folderMeta = {};
  const buf = Buffer.from(bytes);

  if (prof.folderPath && fs.existsSync(prof.folderPath)) {
    try {
      const sub = path.join(prof.folderPath, docRole === "theory" ? "Лекції та Методички" : "Звіти");
      fs.mkdirSync(sub, { recursive: true });
      const dest = path.join(sub, name);
      fs.writeFileSync(dest, buf);
      prof.folderMeta[name] = { mtimeMs: Math.round(fs.statSync(dest).mtimeMs), docRole };
    } catch {}
  }

  const { chunks: newChunks, reportMap, pagesCount, imagesCount, images: reportImgs } = await indexStructuredDocument(name, buf, null, docRole);
  if (!newChunks.length) throw new Error(`У файлі ${name} не знайдено тексту`);
  prof.chunks = [...newChunks, ...(prof.chunks || []).filter((c) => c.docName !== name)];
  if (reportMap) prof.reportMaps[name] = reportMap;
  if (docRole === "report") {
    prof.reportImages[name] = reportImgs || [];
    prof.activeReportDoc = name;
  }
  prof.autoVocabulary = extractAutoTermsFromChunks(prof.chunks);
  saveProfiles();
  broadcastState();
  if (docRole === "report") {
    generateDefensePackForProfile(prof).catch((e) => console.warn("Auto defense pack skipped:", e));
  }
  return { name, role: docRole, chunks: newChunks.length, pages: pagesCount, images: imagesCount, knowledge: prof.chunks, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:setActiveReport", (_e, docName) => {
  const prof = getActiveProfile();
  prof.activeReportDoc = docName || "__all__";
  saveProfiles();
  broadcastState();
  return { activeReportDoc: prof.activeReportDoc, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:toggleDocRole", (_e, docName) => {
  const prof = getActiveProfile();
  const sample = (prof.chunks || []).find((c) => c.docName === docName);
  if (!sample) return { profiles: summarizeProfiles() };
  const nextRole = (sample.docRole || "report") === "report" ? "theory" : "report";
  for (const c of prof.chunks || []) {
    if (c.docName === docName) c.docRole = nextRole;
  }
  if (nextRole === "report") prof.activeReportDoc = docName;
  else if (prof.activeReportDoc === docName) prof.activeReportDoc = null;
  saveProfiles();
  broadcastState();
  return { profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:openSubjectFolder", async () => {
  const prof = getActiveProfile();
  const { root } = ensureSubjectFolderStructure(prof);
  saveProfiles();
  broadcastState();
  await electron.shell.openPath(root);
  return { folderPath: root, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:pickSubjectFolder", async () => {
  const r = await electron.dialog.showOpenDialog(dashboardWin, {
    title: "Оберіть папку цієї дисципліни (зі звітами та лекціями)",
    properties: ["openDirectory", "createDirectory"]
  });
  if (r.canceled || !r.filePaths?.[0]) return null;
  const prof = getActiveProfile();
  prof.folderPath = r.filePaths[0];
  prof.folderMeta = {};
  ensureSubjectFolderStructure(prof);
  saveProfiles();
  const syncRes = await syncProfileFolder(prof);
  return { folderPath: prof.folderPath, ...syncRes, knowledge: prof.chunks, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:syncSubjectFolder", async () => {
  const prof = getActiveProfile();
  if (!prof.folderPath) ensureSubjectFolderStructure(prof);
  const syncRes = await syncProfileFolder(prof);
  return { folderPath: prof.folderPath, ...syncRes, knowledge: prof.chunks, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:deleteDocument", (_e, docName) => {
  const prof = getActiveProfile();
  prof.chunks = (prof.chunks || []).filter((c) => (c.docName || "Нотатки") !== docName);
  if (prof.reportMaps) delete prof.reportMaps[docName];
  if (prof.reportImages) delete prof.reportImages[docName];
  if (prof.folderMeta) delete prof.folderMeta[docName];
  if (prof.activeReportDoc === docName) prof.activeReportDoc = null;
  removeReportImages(docName);
  prof.autoVocabulary = extractAutoTermsFromChunks(prof.chunks);
  if (!prof.chunks.length) prof.defensePack = null;
  saveProfiles();
  broadcastState();
  return { knowledge: prof.chunks, profiles: summarizeProfiles() };
});

electron.ipcMain.handle("sufler:addKnowledge", (_e, { section, text }) => {
  const prof = getActiveProfile();
  if (!text || !text.trim()) return prof.chunks;
  const docName = section || "Нотатки";
  const newChunks = chunkPlainText(text, docName);
  prof.chunks = [...newChunks, ...(prof.chunks || [])];
  saveProfiles();
  broadcastState();
  return prof.chunks;
});

electron.ipcMain.handle("sufler:clearKnowledge", () => {
  const prof = getActiveProfile();
  for (const dn of Object.keys(prof.reportImages || {})) removeReportImages(dn);
  prof.chunks = [];
  prof.reportMaps = {};
  prof.reportImages = {};
  saveProfiles();
  broadcastState();
  return [];
});

electron.ipcMain.handle("sufler:deleteKnowledgeItem", (_e, idx) => {
  const prof = getActiveProfile();
  prof.chunks.splice(idx, 1);
  saveProfiles();
  broadcastState();
  return prof.chunks;
});

electron.ipcMain.handle("sufler:checkUpdate", () => checkForUpdates());
electron.ipcMain.handle("sufler:openExternal", (_e, targetUrl) => {
  const s = String(targetUrl || "");
  if (s.startsWith("https://") || s.startsWith("http://")) {
    return electron.shell.openExternal(s);
  }
  return false;
});

// Usage & Token Statistics IPC
electron.ipcMain.handle("sufler:getStats", () => ({
  total: {
    requests: usageStats.totalRequests,
    inputTokens: usageStats.totalInputTokens,
    outputTokens: usageStats.totalOutputTokens,
    asrRequests: usageStats.totalAsrRequests,
    asrSeconds: usageStats.totalAsrSeconds
  },
  today: usageStats.byDay[todayKey()] || { requests: 0, inputTokens: 0, outputTokens: 0, asrRequests: 0 },
  session: { ...sessionStats },
  byProvider: usageStats.byProvider,
  byDay: usageStats.byDay,
  recent: usageStats.recent
}));

electron.ipcMain.handle("sufler:resetStats", () => {
  usageStats = createEmptyStats();
  sessionStats = {
    startedAt: Date.now(),
    requests: 0,
    inputTokens: 0,
    outputTokens: 0,
    asrRequests: 0,
    asrSeconds: 0,
    firstTokenSumMs: 0,
    firstTokenCount: 0
  };
  saveStats();
  return true;
});

// Session History & Export IPC
electron.ipcMain.handle("sufler:listSessions", () => listSavedSessions());
electron.ipcMain.handle("sufler:getSession", (_e, id) => getSavedSession(id || currentSession?.id));
electron.ipcMain.handle("sufler:deleteSession", (_e, id) => {
  const p = path.join(SESSIONS_DIR, `${path.basename(id)}.json`);
  if (fs.existsSync(p)) fs.rmSync(p, { force: true });
  return listSavedSessions();
});
electron.ipcMain.handle("sufler:exportSession", async (_e, { id, format }) => {
  persistCurrentSession();
  const sess = id ? getSavedSession(id) : currentSession;
  if (!sess || (!sess.items?.length && !sess.transcript?.length)) {
    throw new Error("Сесія порожня — ще немає питань для експорту");
  }
  const fmt = format === "txt" ? "txt" : "md";
  const content = formatSessionForExport(sess, fmt);
  const dateTag = new Date(sess.startedAt).toISOString().slice(0, 10);
  const r = await electron.dialog.showSaveDialog(dashboardWin, {
    title: "Зберегти конспект дзвінка",
    defaultPath: `sufler-konspekt-${dateTag}.${fmt}`,
    filters: [{ name: fmt.toUpperCase(), extensions: [fmt] }]
  });
  if (r.canceled || !r.filePath) return null;
  fs.writeFileSync(r.filePath, content, "utf8");
  return r.filePath;
});

// Audio & Levels IPC
electron.ipcMain.on("sufler:audio", (_e, m) => {
  if (!state.listening) return;
  whisper.push({
    utteranceId: m.utteranceId,
    source: m.source,
    pcm: new Int16Array(m.pcm),
    final: m.final
  }, handleAsrSegment);
});

electron.ipcMain.on("sufler:level", (_e, m) => {
  state.levels[m.source] = m.rms;
  if (dashboardWin && !dashboardWin.isDestroyed()) {
    dashboardWin.webContents.send("sufler:levels", state.levels);
  }
});

electron.ipcMain.on("sufler:audio-status", (_e, m) => {
  state.status[m.source === "user" ? "mic" : "system"] = {
    state: m.state,
    label: m.label
  };
  broadcastState();
});

electron.app.on("before-quit", () => {
  quitting = true;
  archiveCurrentAnswerIfDone();
  persistCurrentSession();
  whisper?.stop();
  electron.globalShortcut.unregisterAll();
});
