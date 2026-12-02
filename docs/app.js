import { shannonEntropy, zlibCompress } from "./engine.js";

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("./sw.js").catch(() => {});
}

const worker = new Worker("./worker.js", { type: "module" });
let reqCounter = 0;
const pending = new Map();

const androidBridge = globalThis.BlackHoleAndroid || null;
const androidNativeActive = Boolean(androidBridge?.hasNativeCmix?.());

function u8ToBase64(u8) {
  let bin = "";
  const chunk = 0x4000;
  for (let i = 0; i < u8.length; i += chunk) {
    bin += String.fromCharCode(...u8.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function base64ToU8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

worker.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "bridge") {
    try {
      const b64In = u8ToBase64(new Uint8Array(msg.data));
      let b64Out;
      if (msg.method === "cmixCompress") {
        b64Out = androidBridge.nativeCmixCompress(b64In);
      } else if (msg.method === "cmixDecompress") {
        b64Out = androidBridge.nativeCmixDecompress(b64In, msg.extra);
      } else if (msg.method === "zlibCompress") {
        b64Out = androidBridge.nativeZlibCompress(b64In);
      } else if (msg.method === "zlibDecompress") {
        b64Out = androidBridge.nativeZlibDecompress(b64In);
      } else if (msg.method === "prankForward") {
        b64Out = androidBridge.nativePrankForward(b64In);
      } else if (msg.method === "prankInverse") {
        b64Out = androidBridge.nativePrankInverse(b64In);
      } else {
        throw new Error(`Неизвестный метод native-моста: ${msg.method}`);
      }
      const outU8 = base64ToU8(b64Out);
      worker.postMessage(
        { type: "bridge_reply", rpcId: msg.rpcId, data: outU8.buffer },
        [outU8.buffer],
      );
    } catch (err) {
      worker.postMessage({
        type: "bridge_reply",
        rpcId: msg.rpcId,
        error: err?.message || String(err),
      });
    }
    return;
  }

  const entry = pending.get(msg.id);
  if (!entry) return;
  if (msg.type === "progress") {
    entry.onProgress?.(msg.progress, msg.stage);
  } else if (msg.type === "done") {
    pending.delete(msg.id);
    entry.resolve(msg.result);
  } else if (msg.type === "error") {
    pending.delete(msg.id);
    entry.reject(new Error(msg.error));
  }
};

function callWorker(action, payload, transfer = [], onProgress = null) {
  return new Promise((resolve, reject) => {
    const id = ++reqCounter;
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage(
      {
        id,
        action,
        payload: { ...payload, useAndroidNative: androidNativeActive },
      },
      transfer,
    );
  });
}

// Состояние
let currentBytes = null;
let currentFilename = "payload.bin";
let currentFileType = "";
let currentMode = "balanced";
let lastArchive = null;
let serverOnline = false;
let unpackArchiveBytes = null;

// Элементы
const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const inputMeta = document.getElementById("inputMeta");
const fileHintBox = document.getElementById("fileHintBox");
const photoCard = document.getElementById("photoCard");
const photoQuality = document.getElementById("photoQuality");
const photoQualityVal = document.getElementById("photoQualityVal");
const compressPhotoBtn = document.getElementById("compressPhotoBtn");
const photoStatus = document.getElementById("photoStatus");
const pasteInput = document.getElementById("pasteInput");
const loadPasteBtn = document.getElementById("loadPasteBtn");
const compressBtn = document.getElementById("compressBtn");
const progressWrap = document.getElementById("progressWrap");
const progressFill = document.getElementById("progressFill");
const progressText = document.getElementById("progressText");
const resultCard = document.getElementById("resultCard");
const resultExplain = document.getElementById("resultExplain");
const useServerBoost = document.getElementById("useServerBoost");
const boostWrap = document.getElementById("boostWrap");
const serverPill = document.getElementById("serverPill");
const serverLabel = document.getElementById("serverLabel");
const engineStatus = document.getElementById("engineStatus");

// Определение движка: нативное ARM64 C99 ядро в APK или сервер
if (androidNativeActive) {
  serverPill.classList.add("online");
  serverLabel.textContent = "Android ARM64 C99";
  engineStatus.textContent = "Нативное C99 NDK-ядро активно";
} else if (androidBridge) {
  serverPill.classList.add("online");
  serverLabel.textContent = "Android APK";
  engineStatus.textContent = "Автономный движок Android";
} else {
  fetch("./api/health")
    .then((r) => (r.ok ? r.json() : null))
    .then((info) => {
      if (info?.ok) {
        serverOnline = true;
        serverPill.classList.add("online");
        serverLabel.textContent = info.c_kernel
          ? "Сервер C99+LZMA2"
          : "Сервер LZMA2";
        engineStatus.textContent = "Гибридный режим: телефон + сервер";
        boostWrap.hidden = false;
        useServerBoost.checked = true;
      }
    })
    .catch(() => {});
}

function fmtBytes(n) {
  if (n < 1024) return `${n} Б`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} КБ`;
  return `${(n / 1048576).toFixed(2)} МБ`;
}

const ALREADY_COMPRESSED_EXTS = new Set([
  "jpg",
  "jpeg",
  "png",
  "webp",
  "heic",
  "heif",
  "gif",
  "mp4",
  "mov",
  "mkv",
  "avi",
  "webm",
  "mp3",
  "aac",
  "m4a",
  "ogg",
  "opus",
  "flac",
  "zip",
  "rar",
  "7z",
  "gz",
  "xz",
  "bz2",
  "zst",
  "apk",
  "pdf",
  "docx",
  "xlsx",
]);

const IMAGE_EXTS = new Set(["jpg", "jpeg", "png", "webp", "bmp", "gif"]);

function isImageFile(name, mime) {
  if (mime && mime.startsWith("image/")) return true;
  const ext = name.split(".").pop()?.toLowerCase() || "";
  return IMAGE_EXTS.has(ext);
}

function setPayload(bytes, name, mime = "") {
  currentBytes = bytes;
  currentFilename = name;
  currentFileType = mime;
  inputMeta.textContent = `${name} • ${fmtBytes(bytes.length)}`;
  compressBtn.disabled = false;
  resultCard.hidden = true;
  photoStatus.textContent = "";

  const ext = name.split(".").pop()?.toLowerCase() || "";
  const ent = shannonEntropy(bytes.subarray(0, Math.min(bytes.length, 32768)));

  if (ALREADY_COMPRESSED_EXTS.has(ext) || ent > 7.9) {
    fileHintBox.hidden = false;
    fileHintBox.innerHTML =
      `<strong>Файл уже предварительно сжат</strong> (энтропия <code>${ent.toFixed(2)} / 8.00 бит/Б</code>). ` +
      `Форматы <code>.${ext || "bin"}</code> (фото, видео, PDF, архивы) уже упакованы внутри, поэтому сжатие <strong>без потерь</strong> оставит почти тот же вес (защита <code>STORE</code>).`;
  } else {
    fileHintBox.hidden = true;
  }

  photoCard.hidden = !isImageFile(name, mime);
}

// Встроенные пресеты для демонстрации
function makePreset(kind) {
  if (kind === "ndjson") {
    const lines = [];
    const services = [
      "auth-edge",
      "quant-router",
      "ingest-worker",
      "risk-core",
    ];
    for (let i = 0; i < 600; i++) {
      lines.push(
        JSON.stringify({
          ts: `2026-12-02T00:${String((i >> 6) % 60).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}.${String((i * 137) % 1000).padStart(3, "0")}Z`,
          svc: services[i & 3],
          lvl: i % 9 === 0 ? "WARN" : "INFO",
          status: i % 11 === 0 ? 502 : 200,
          ms: +(3.5 + (i % 41) * 0.25).toFixed(2),
          trace: `tr-${100000 + (i >> 2)}`,
        }),
      );
    }
    return [new TextEncoder().encode(lines.join("\n") + "\n"), "logs.ndjson"];
  }
  if (kind === "csv") {
    const rows = ["ts_ms,node,temp_c,humidity,pressure,battery_mv,state"];
    for (let i = 0; i < 1200; i++) {
      rows.push(
        `${1796160000000 + i * 250},node-${i % 12},${(22 + Math.sin(i * 0.05) * 3).toFixed(2)},${(45 + Math.cos(i * 0.03) * 4).toFixed(2)},${(1013 + Math.sin(i * 0.01)).toFixed(2)},${4200 - (i >> 4)},OK`,
      );
    }
    return [new TextEncoder().encode(rows.join("\n") + "\n"), "telemetry.csv"];
  }
  if (kind === "wave") {
    const buf = new ArrayBuffer(20000 * 4);
    const dv = new DataView(buf);
    for (let i = 0; i < 20000; i++) {
      const v = Math.round(
        Math.sin(i * 0.02) * 100000 +
          Math.cos(i * 0.007) * 40000 +
          (i % 13) * 2,
      );
      dv.setInt32(i * 4, v, true);
    }
    return [new Uint8Array(buf), "signal_i32.bin"];
  }
  const noise = new Uint8Array(32768);
  crypto.getRandomValues(noise);
  return [noise, "random_entropy.bin"];
}

document.querySelectorAll(".chip[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const [data, name] = makePreset(btn.dataset.preset);
    setPayload(data, name);
  });
});

loadPasteBtn.addEventListener("click", () => {
  const txt = pasteInput.value;
  if (!txt) return;
  setPayload(new TextEncoder().encode(txt), "pasted.txt", "text/plain");
});

fileInput.addEventListener("change", async () => {
  const f = fileInput.files?.[0];
  if (!f) return;
  const buf = await f.arrayBuffer();
  setPayload(new Uint8Array(buf), f.name, f.type || "");
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () =>
  dropzone.classList.remove("dragover"),
);
dropzone.addEventListener("drop", async (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const f = e.dataTransfer.files?.[0];
  if (!f) return;
  setPayload(new Uint8Array(await f.arrayBuffer()), f.name, f.type || "");
});

// Сжатие изображений в WebP (Lossy с выбором качества)
photoQuality.addEventListener("input", () => {
  photoQualityVal.textContent = `${photoQuality.value}%`;
});

compressPhotoBtn.addEventListener("click", async () => {
  if (!currentBytes) return;
  compressPhotoBtn.disabled = true;
  photoStatus.textContent = "Перекодирую изображение в WebP...";
  try {
    const blob = new Blob([currentBytes], {
      type: currentFileType || "image/jpeg",
    });
    const imgUrl = URL.createObjectURL(blob);
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () =>
        reject(new Error("Не удалось декодировать изображение"));
      el.src = imgUrl;
    });
    URL.revokeObjectURL(imgUrl);

    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0);

    const q = Number(photoQuality.value) / 100;
    let outBlob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/webp", q),
    );
    let outExt = "webp";
    if (!outBlob || outBlob.type !== "image/webp") {
      outBlob = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", q),
      );
      outExt = "jpg";
    }
    const outBytes = new Uint8Array(await outBlob.arrayBuffer());
    const baseName = currentFilename.replace(/\.[^.]+$/, "");
    const outName = `${baseName}_opt.${outExt}`;
    const ratio = currentBytes.length / outBytes.length;
    photoStatus.textContent = `Готово: ${fmtBytes(currentBytes.length)} → ${fmtBytes(outBytes.length)} (${ratio.toFixed(2)}× меньше)! Сохраняю...`;
    triggerDownload(outBytes, outName);
  } catch (err) {
    photoStatus.textContent = `Ошибка: ${err.message}`;
  } finally {
    compressPhotoBtn.disabled = false;
  }
});

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document
      .querySelectorAll(".mode-btn")
      .forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentMode = btn.dataset.mode;
  });
});

function drawSpectrum(rawBytes, ratio) {
  const canvas = document.getElementById("spectrumCanvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 320;
  const h = 110;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const hist = new Uint32Array(64);
  const step = Math.max(1, Math.floor(rawBytes.length / 65536));
  let maxC = 1;
  for (let i = 0; i < rawBytes.length; i += step) {
    const bin = rawBytes[i] >>> 2;
    hist[bin]++;
    if (hist[bin] > maxC) maxC = hist[bin];
  }

  const barW = w / 64;
  for (let i = 0; i < 64; i++) {
    const norm = hist[i] / maxC;
    const bh = Math.max(2, norm * (h - 22));
    const grad = ctx.createLinearGradient(0, h - bh, 0, h);
    grad.addColorStop(0, "#22d3ee");
    grad.addColorStop(1, "#7c3aed");
    ctx.fillStyle = grad;
    ctx.fillRect(i * barW + 1, h - bh - 4, Math.max(1.5, barW - 2), bh);
  }
  ctx.fillStyle = "#8b95b0";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(`Плотность байт 0x00..0xFF | Итог: ${ratio.toFixed(2)}×`, 6, 13);
}

function renderResults(stats, archiveBytes, verifiedLabel) {
  lastArchive = archiveBytes;
  resultCard.hidden = false;
  document.getElementById("kpiRatio").textContent =
    `${stats.ratio.toFixed(2)}×`;
  document.getElementById("kpiSaved").textContent =
    `${stats.savedPct.toFixed(1)}%`;
  document.getElementById("kpiOut").textContent = fmtBytes(
    stats.compressedBytes,
  );
  document.getElementById("kpiEntropy").textContent =
    `${stats.entropy.toFixed(2)} б/Б`;
  document.getElementById("kpiBpb").textContent =
    stats.bpb != null ? `${stats.bpb.toFixed(2)} б/Б` : "—";
  document.getElementById("kpiTop1").textContent =
    stats.top1HitPct != null ? `${stats.top1HitPct.toFixed(1)}%` : "—";
  document.getElementById("kpiDedup").textContent = fmtBytes(
    stats.dedupSavedBytes,
  );
  document.getElementById("kpiSpeed").textContent =
    `${stats.throughputMBs.toFixed(2)} МБ/с`;
  document.getElementById("shaBox").textContent = `SHA-256: ${stats.sha256Hex}`;
  document.getElementById("verifyTag").textContent = verifiedLabel;

  const pipesObj = stats.pipelines || {};
  const winPipe = Object.keys(pipesObj).join(", ") || "STORE";
  resultExplain.hidden = false;
  if (stats.ratio <= 1.02 || winPipe === "STORE") {
    resultExplain.className = "explain-banner";
    resultExplain.innerHTML =
      `<strong>Почему вес не изменился (${stats.ratio.toFixed(2)}×):</strong><br/>` +
      `Энтропия входных данных <code>${stats.entropy.toFixed(2)} бит/Б</code> (почти максимум 8.00). ` +
      `Этот файл уже сжат внутри (фото/видео/архив/PDF) либо содержит случайный шум. Без потери данных ужать его сильнее математически нельзя, поэтому сработал <code>STORE</code> — файл сохранён как есть без раздувания.`;
  } else {
    resultExplain.className = "explain-banner good";
    const predNote =
      stats.top1HitPct != null
        ? ` Предиктор угадал <strong>${stats.top1HitPct.toFixed(1)}%</strong> байт с 1-й попытки (топ-3: ${stats.top3HitPct.toFixed(1)}%), сжав поток с <code>${stats.entropy.toFixed(2)}</code> до <code>${(stats.bpb || 0).toFixed(2)} бит/Б</code>.`
        : "";
    resultExplain.innerHTML =
      `<strong>Сработала связка <code>${winPipe}</code>:</strong><br/>` +
      `Размер уменьшился с <strong>${fmtBytes(stats.originalBytes || currentBytes.length)}</strong> до <strong>${fmtBytes(stats.compressedBytes)}</strong> (` +
      `экономия <strong>${stats.savedPct.toFixed(1)}%</strong>) со 100% побитовым восстановлением.${predNote}`;
  }

  const raceList = document.getElementById("raceList");
  raceList.innerHTML = "";
  const firstRace = stats.raceLogs?.[0]?.candidates || [];
  if (firstRace.length === 0) {
    const pipes = Object.entries(pipesObj)
      .map(([k, v]) => `${k} (${v})`)
      .join(", ");
    const row = document.createElement("div");
    row.className = "race-row winner";
    row.innerHTML = `<span class="mono">${pipes || "STORE"}</span><span class="mono">${fmtBytes(stats.compressedBytes)}</span><span class="mono muted">${stats.elapsedMs.toFixed(0)} мс</span>`;
    raceList.appendChild(row);
  } else {
    const winName = stats.raceLogs[0].winner;
    firstRace.slice(0, 6).forEach((cand) => {
      const row = document.createElement("div");
      row.className = `race-row ${cand.pipeline === winName ? "winner" : ""}`;
      row.innerHTML = `<span class="mono">${cand.pipeline}</span><span class="mono">${fmtBytes(cand.bytes)}</span><span class="mono muted">${cand.ms.toFixed(1)} мс</span>`;
      raceList.appendChild(row);
    });
  }

  drawSpectrum(currentBytes, stats.ratio);
}

compressBtn.addEventListener("click", async () => {
  if (!currentBytes) return;
  compressBtn.disabled = true;
  progressWrap.hidden = false;
  progressFill.style.width = "10%";
  progressText.textContent = "Разбиваю на блоки и запускаю гонку алгоритмов...";

  try {
    if (serverOnline && useServerBoost.checked) {
      const t0 = performance.now();
      const resp = await fetch(
        `./api/compress?mode=${encodeURIComponent(currentMode)}&name=${encodeURIComponent(currentFilename)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: currentBytes,
        },
      );
      if (!resp.ok) throw new Error(await resp.text());
      const archiveBuf = new Uint8Array(await resp.arrayBuffer());
      const dt = performance.now() - t0;
      const meta = JSON.parse(resp.headers.get("X-BlackHole-Stats") || "{}");
      progressFill.style.width = "100%";
      progressText.textContent = "Готово (Сервер C99+LZMA2)";
      renderResults(
        {
          originalBytes: currentBytes.length,
          ratio: meta.ratio || currentBytes.length / archiveBuf.length,
          savedPct:
            meta.space_saved_pct ||
            ((currentBytes.length - archiveBuf.length) / currentBytes.length) *
              100,
          compressedBytes: archiveBuf.length,
          entropy: shannonEntropy(
            currentBytes.subarray(0, Math.min(currentBytes.length, 32768)),
          ),
          dedupSavedBytes: meta.dedup_saved_bytes || 0,
          throughputMBs: currentBytes.length / 1048576 / (dt / 1000),
          sha256Hex: meta.sha256_hex || "проверено-сервером",
          pipelines: meta.pipelines || {},
          elapsedMs: dt,
          raceLogs: [],
        },
        archiveBuf,
        "Сервер C99",
      );
    } else {
      const copy = currentBytes.slice();
      const res = await callWorker(
        "compress",
        { data: copy.buffer, mode: currentMode, filename: currentFilename },
        [copy.buffer],
        (p, stage) => {
          progressFill.style.width = `${Math.round(p * 100)}%`;
          progressText.textContent = `Блок ${Math.round(p * 100)}% • Победил: ${stage}`;
        },
      );
      renderResults(
        res.stats,
        new Uint8Array(res.archive),
        androidNativeActive ? "ARM64 C99" : "Локально",
      );
      progressText.textContent = `Готово за ${res.stats.elapsedMs.toFixed(0)} мс`;
    }
  } catch (err) {
    progressText.textContent = `Ошибка: ${err.message}`;
  } finally {
    compressBtn.disabled = false;
  }
});

function triggerDownload(bytes, filename) {
  if (androidBridge?.saveFileBase64) {
    androidBridge.saveFileBase64(filename, u8ToBase64(bytes));
    return;
  }
  const blob = new Blob([bytes], { type: "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

document.getElementById("downloadBtn").addEventListener("click", () => {
  if (!lastArchive) return;
  triggerDownload(lastArchive, `${currentFilename}.bh`);
});

document.getElementById("verifyBtn").addEventListener("click", async () => {
  if (!lastArchive || !currentBytes) return;
  const tag = document.getElementById("verifyTag");
  tag.textContent = "Проверяю...";
  try {
    let restored;
    if (serverOnline && useServerBoost.checked) {
      const resp = await fetch("./api/decompress", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: lastArchive,
      });
      if (!resp.ok) throw new Error(await resp.text());
      restored = new Uint8Array(await resp.arrayBuffer());
    } else {
      const copy = lastArchive.slice();
      const res = await callWorker("decompress", { archive: copy.buffer }, [
        copy.buffer,
      ]);
      restored = new Uint8Array(res.data);
    }
    let exact = restored.length === currentBytes.length;
    if (exact) {
      for (let i = 0; i < restored.length; i++) {
        if (restored[i] !== currentBytes[i]) {
          exact = false;
          break;
        }
      }
    }
    tag.textContent = exact ? "100% ТОЧНО (OK)" : "РАСХОЖДЕНИЕ";
  } catch (err) {
    tag.textContent = `ОШИБКА: ${err.message}`;
  }
});

// Вкладка распаковки
document.getElementById("unpackInput").addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  unpackArchiveBytes = new Uint8Array(await f.arrayBuffer());
  document.getElementById("unpackMeta").textContent =
    `${f.name} • ${fmtBytes(unpackArchiveBytes.length)}`;
  const copy = unpackArchiveBytes.slice();
  try {
    const info = await callWorker("inspect", { archive: copy.buffer }, [
      copy.buffer,
    ]);
    document.getElementById("inspectBox").hidden = false;
    document.getElementById("uOrig").textContent = fmtBytes(info.origLen);
    document.getElementById("uComp").textContent = fmtBytes(
      info.compressedBytes,
    );
    document.getElementById("uChunks").textContent =
      `${info.uniqueChunks}/${info.totalChunks}`;
    document.getElementById("uDedup").textContent = fmtBytes(
      info.dedupSavedBytes,
    );
    document.getElementById("uPipes").textContent =
      `Пайплайны: ${Object.entries(info.pipelines)
        .map(([k, v]) => `${k}(${v})`)
        .join(", ")}`;
    document.getElementById("uSha").textContent = `SHA-256: ${info.sha256Hex}`;
    document.getElementById("unpackStatus").textContent = "";
  } catch (err) {
    document.getElementById("unpackStatus").textContent =
      `Ошибка: ${err.message}`;
  }
});

document.getElementById("extractBtn").addEventListener("click", async () => {
  if (!unpackArchiveBytes) return;
  const st = document.getElementById("unpackStatus");
  st.textContent = "Распаковываю и проверяю SHA-256...";
  try {
    const copy = unpackArchiveBytes.slice();
    const res = await callWorker("decompress", { archive: copy.buffer }, [
      copy.buffer,
    ]);
    const outBytes = new Uint8Array(res.data);
    st.textContent = `SHA-256 подтверждён (${res.sha256Hex.slice(0, 16)}...) • ${fmtBytes(outBytes.length)}`;
    triggerDownload(outBytes, res.filename);
  } catch (err) {
    st.textContent = `Ошибка: ${err.message}`;
  }
});

// Вкладка теста
document.getElementById("runBenchBtn").addEventListener("click", async () => {
  const btn = document.getElementById("runBenchBtn");
  const out = document.getElementById("benchOut");
  btn.disabled = true;
  out.textContent = "Запускаю тест на процессоре телефона...\n";
  try {
    const cases = ["ndjson", "csv", "wave", "noise"];
    for (const kind of cases) {
      const [data, name] = makePreset(kind);
      const tG0 = performance.now();
      const gz = await zlibCompress(data);
      const tG1 = performance.now();

      const c1 = data.slice();
      const bh = await callWorker(
        "compress",
        { data: c1.buffer, mode: "singularity", filename: name },
        [c1.buffer],
      );
      const st = bh.stats;
      const win = Object.keys(st.pipelines).join("+");
      out.textContent +=
        `\n[${name}] ${fmtBytes(data.length)}\n` +
        `  Обычный Deflate : ${fmtBytes(gz.length).padStart(9)} (${(data.length / gz.length).toFixed(2)}×) ${(tG1 - tG0).toFixed(0)} мс\n` +
        `  BlackHole       : ${fmtBytes(st.compressedBytes).padStart(9)} (${st.ratio.toFixed(2)}×) ${st.elapsedMs.toFixed(0)} мс [${win}]\n`;
    }
  } catch (err) {
    out.textContent += `\nОшибка: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// Нижняя навигация
document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document
      .querySelectorAll(".nav-item")
      .forEach((b) => b.classList.remove("active"));
    document
      .querySelectorAll(".tab-panel")
      .forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${tab}`).classList.add("active");
  });
});
