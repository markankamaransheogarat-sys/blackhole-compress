/**
 * BlackHole (BH01) Isomorphic Compression Engine (Browser WebWorker + Node.js)
 *
 * Implements bit-compatible BH01 archive framing, FastCDC Gear-hash dedup,
 * invertible transforms (DELT, COLM, BWT+MTF+RLE0, BCJ, DICT), and the
 * PAQ-style bit-level Context-Mixing Adaptive Arithmetic Coder (BH-CMIX).
 */

export const MAGIC = new Uint8Array([0x42, 0x48, 0x30, 0x31]); // "BH01"
export const FLAG_IS_DIR = 0x01;

export const TRANSFORM_RAW = 0;
export const TRANSFORM_DELTA = 1;
export const TRANSFORM_BWT = 2;
export const TRANSFORM_COLUMNAR = 3;
export const TRANSFORM_BCJ = 4;
export const TRANSFORM_DICT = 5;
export const TRANSFORM_REPACK = 6;
export const TRANSFORM_PRED2 = 7;
export const TRANSFORM_MIDOUT = 8;
export const TRANSFORM_GRAMMAR = 9;
export const TRANSFORM_PRANK = 10;

export const CODEC_STORE = 0;
export const CODEC_ZLIB = 1;
export const CODEC_CMIX = 4;

export const TRANSFORM_NAMES = {
  [TRANSFORM_RAW]: "RAW",
  [TRANSFORM_DELTA]: "DELT",
  [TRANSFORM_BWT]: "BWT+MTF+RLE0",
  [TRANSFORM_COLUMNAR]: "COLM",
  [TRANSFORM_BCJ]: "BCJ-x86",
  [TRANSFORM_DICT]: "DICT",
  [TRANSFORM_REPACK]: "REPACK",
  [TRANSFORM_PRED2]: "PRED2",
  [TRANSFORM_MIDOUT]: "MIDOUT-W53",
  [TRANSFORM_GRAMMAR]: "REPAIR-CFG",
  [TRANSFORM_PRANK]: "PRANK-AI",
};

export const CODEC_NAMES = {
  [CODEC_STORE]: "STORE",
  [CODEC_ZLIB]: "ZLIB",
  [CODEC_CMIX]: "BH-CMIX",
};

// ---------------------------------------------------------------------------
// Portable SHA-256 & ZLIB Deflate (Browser WebCrypto/CompressionStream + Node)
// ---------------------------------------------------------------------------

let _nodeCrypto = null;
let _nodeZlib = null;

async function ensureNodeModules() {
  if (typeof process !== "undefined" && process.versions?.node) {
    if (!_nodeCrypto) _nodeCrypto = await import("node:crypto");
    if (!_nodeZlib) _nodeZlib = await import("node:zlib");
  }
}

export async function sha256Bytes(data) {
  if (globalThis.crypto?.subtle) {
    const dig = await globalThis.crypto.subtle.digest("SHA-256", data);
    return new Uint8Array(dig);
  }
  await ensureNodeModules();
  return new Uint8Array(_nodeCrypto.createHash("sha256").update(data).digest());
}

export function bytesToHex(u8) {
  let out = "";
  for (let i = 0; i < u8.length; i++) {
    out += u8[i].toString(16).padStart(2, "0");
  }
  return out;
}

async function runStreamTransform(stream, data) {
  const writer = stream.writable.getWriter();
  writer.write(data);
  writer.close();
  const reader = stream.readable.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.length;
  }
  const res = new Uint8Array(total);
  let off = 0;
  for (const ch of chunks) {
    res.set(ch, off);
    off += ch.length;
  }
  return res;
}

let _externalBackends = null;

export function setExternalBackends(backends) {
  _externalBackends = backends;
}

export async function zlibCompress(data) {
  if (_externalBackends?.zlibCompress) {
    return _externalBackends.zlibCompress(data);
  }
  if (typeof CompressionStream !== "undefined") {
    return runStreamTransform(new CompressionStream("deflate"), data);
  }
  await ensureNodeModules();
  return new Uint8Array(_nodeZlib.deflateSync(data, { level: 9 }));
}

export async function zlibDecompress(data) {
  if (_externalBackends?.zlibDecompress) {
    return _externalBackends.zlibDecompress(data);
  }
  if (typeof DecompressionStream !== "undefined") {
    return runStreamTransform(new DecompressionStream("deflate"), data);
  }
  await ensureNodeModules();
  return new Uint8Array(_nodeZlib.inflateSync(data));
}

// ---------------------------------------------------------------------------
// Varints & Entropy
// ---------------------------------------------------------------------------

export function encodeUvarint(n) {
  let val = BigInt(n);
  if (val < 0n) throw new Error("Negative varint");
  const out = [];
  while (true) {
    const byte = Number(val & 0x7fn);
    val >>= 7n;
    if (val > 0n) {
      out.push(byte | 0x80);
    } else {
      out.push(byte);
      return new Uint8Array(out);
    }
  }
}

export function decodeUvarint(buf, offset) {
  let shift = 0n;
  let res = 0n;
  let off = offset;
  while (off < buf.length) {
    const b = buf[off++];
    res |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) return [Number(res), off];
    shift += 7n;
    if (shift > 63n) throw new Error("Varint overflow");
  }
  throw new Error("Truncated varint");
}

export function shannonEntropy(data) {
  const n = data.length;
  if (n === 0) return 0;
  const counts = new Uint32Array(256);
  for (let i = 0; i < n; i++) counts[data[i]]++;
  let ent = 0;
  for (let i = 0; i < 256; i++) {
    const c = counts[i];
    if (c > 0) {
      const p = c / n;
      ent -= p * Math.log2(p);
    }
  }
  return ent;
}

// ---------------------------------------------------------------------------
// FastCDC Gear-Hash Chunker + Dedup
// ---------------------------------------------------------------------------

const GEAR = (() => {
  const tbl = new BigUint64Array(256);
  let state = 0x9e3779b97f4a7c15n;
  const mask = 0xffffffffffffffffn;
  for (let i = 0; i < 256; i++) {
    state = (state + 0x9e3779b97f4a7c15n) & mask;
    let z = state;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & mask;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & mask;
    z = z ^ (z >> 31n);
    tbl[i] = z;
  }
  return tbl;
})();

export function fastcdcSplit(
  data,
  minSize = 16384,
  avgSize = 65536,
  maxSize = 262144,
) {
  const n = data.length;
  if (n === 0) return [];
  if (n <= minSize) return [data];

  const bits = Math.max(8, avgSize.toString(2).length - 1);
  const maskS = BigInt((1 << (bits + 1)) - 1);
  const maskL = BigInt((1 << (bits - 1)) - 1);
  const mask64 = 0xffffffffffffffffn;

  const chunks = [];
  let pos = 0;
  while (pos < n) {
    const remaining = n - pos;
    if (remaining <= minSize) {
      chunks.push(data.subarray(pos));
      break;
    }
    const limit = Math.min(remaining, maxSize);
    const normal = Math.min(limit, avgSize);
    let fp = 0n;
    let cut = limit;
    let i = minSize;
    for (; i < normal; i++) {
      fp = ((fp << 1n) + GEAR[data[pos + i]]) & mask64;
      if ((fp & maskS) === 0n) {
        cut = i + 1;
        break;
      }
    }
    if (i >= normal) {
      for (; i < limit; i++) {
        fp = ((fp << 1n) + GEAR[data[pos + i]]) & mask64;
        if ((fp & maskL) === 0n) {
          cut = i + 1;
          break;
        }
      }
    }
    chunks.push(data.subarray(pos, pos + cut));
    pos += cut;
  }
  return chunks;
}

export async function deduplicateData(data) {
  if (data.length === 0) {
    return {
      uniqueChunks: [],
      chunkIndices: [],
      totalInputBytes: 0,
      dedupSavedBytes: 0,
    };
  }
  const rawChunks =
    data.length <= 262144 ? [data] : fastcdcSplit(data, 16384, 65536, 262144);
  const seen = new Map();
  const uniqueChunks = [];
  const chunkIndices = [];
  let saved = 0;
  for (const ch of rawChunks) {
    const key = bytesToHex(await sha256Bytes(ch));
    let idx = seen.get(key);
    if (idx === undefined) {
      idx = uniqueChunks.length;
      seen.set(key, idx);
      uniqueChunks.push(ch);
    } else {
      saved += ch.length;
    }
    chunkIndices.push(idx);
  }
  return {
    uniqueChunks,
    chunkIndices,
    totalInputBytes: data.length,
    dedupSavedBytes: saved,
  };
}

// ---------------------------------------------------------------------------
// PAQ-Style Bit-Level Context Mixer (Bit-Compatible with bh_cmix.c)
// ---------------------------------------------------------------------------

const TAB_BITS_18 = 1 << 18;
const TAB_BITS_19 = 1 << 19;
const TAB_BITS_20 = 1 << 20;
const MATCH_TAB_SIZE = 1 << 20;
const MATCH_WINDOW = 1 << 22;

const AC_HALF = 0x80000000;
const AC_QUARTER = 0x40000000;
const AC_THREE_Q = 0xc0000000;

const [STRETCH_TAB, SQUASH_TAB] = (() => {
  const stretch = new Int32Array(4096);
  const squash = new Uint16Array(4096);
  for (let i = 0; i < 4096; i++) {
    const p = (i + 0.5) / 4096.0;
    const val = Math.round(256.0 * Math.log(p / (1.0 - p)));
    stretch[i] = Math.max(-2047, Math.min(2047, val));
  }
  for (let i = 0; i < 4096; i++) {
    const d = (i - 2048) / 256.0;
    const sig = 4096.0 / (1.0 + Math.exp(-d));
    const ip = Math.round(sig);
    squash[i] = Math.max(1, Math.min(4095, ip));
  }
  return [stretch, squash];
})();

function hash32(a, b) {
  let h = (Math.imul(a, 2654435761) ^ Math.imul(b, 2246822519)) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, 2246822519) >>> 0;
  h ^= h >>> 13;
  return h >>> 0;
}

function hashBytes(hist, n, c0) {
  let h = (2166136261 ^ c0) >>> 0;
  for (let i = 0; i < n; i++) {
    h ^= hist[i];
    h = Math.imul(h, 16777619) >>> 0;
  }
  h ^= h >>> 16;
  return h >>> 0;
}

function isWordByte(b) {
  return (
    (b >= 97 && b <= 122) ||
    (b >= 65 && b <= 90) ||
    (b >= 48 && b <= 57) ||
    b === 95
  );
}

function byteClass(b) {
  if (b >= 97 && b <= 122) return 2;
  if (b >= 65 && b <= 90) return 3;
  if (b >= 48 && b <= 57) return 4;
  if (b === 32 || b === 10 || b === 13 || b === 9) return 1;
  if (b >= 33 && b <= 126) return 5;
  if (b >= 128) return 6;
  return 0;
}

const N_MODELS = 11;

function createCmixModel() {
  const t0 = new Uint16Array(256).fill(0x8000);
  const t1 = new Uint16Array(65536).fill(0x8000);
  const t2 = new Uint16Array(TAB_BITS_19).fill(0x8000);
  const t3 = new Uint16Array(TAB_BITS_20).fill(0x8000);
  const t4 = new Uint16Array(TAB_BITS_20).fill(0x8000);
  const t6 = new Uint16Array(TAB_BITS_20).fill(0x8000);
  const tw = new Uint16Array(TAB_BITS_19).fill(0x8000);
  const ts = new Uint16Array(TAB_BITS_18).fill(0x8000);
  const ts2 = new Uint16Array(TAB_BITS_18).fill(0x8000);
  const tc = new Uint16Array(TAB_BITS_18).fill(0x8000);
  const sse = new Uint16Array(8192);
  for (let c = 0; c < 256; c++) {
    for (let q = 0; q < 32; q++) {
      const pInit = Math.max(1, Math.min(4095, q * 128 + 64));
      sse[(c << 5) | q] = (pInit << 4) | 4;
    }
  }
  const matchTab = new Uint32Array(MATCH_TAB_SIZE);
  const weights = new Int32Array(2048 * N_MODELS);
  const initW = [112, 176, 240, 304, 304, 272, 240, 176, 176, 128, 384];
  for (let c = 0; c < 2048; c++) {
    const base = c * N_MODELS;
    for (let k = 0; k < N_MODELS; k++) weights[base + k] = initW[k];
  }
  return { t0, t1, t2, t3, t4, t6, tw, ts, ts2, tc, sse, matchTab, weights };
}

function stateProb(s) {
  const p = s >>> 4;
  return p < 1 ? 1 : p > 4095 ? 4095 : p;
}

function stateUpdate(tab, idx, bit) {
  const st = tab[idx];
  let p = st >>> 4;
  let cnt = st & 0x0f;
  const rate = 2 + (cnt >>> 2);
  if (bit) {
    p = p + ((4096 - p) >>> rate);
    if (p > 4095) p = 4095;
  } else {
    p = p - (p >>> rate);
    if (p < 1) p = 1;
  }
  if (cnt < 15) cnt++;
  tab[idx] = (p << 4) | cnt;
}

export function cmixCompress(input) {
  const n = input.length;
  if (n === 0) return new Uint8Array(0);
  const m = createCmixModel();

  let cap = (n >>> 1) + 4096;
  let buf = new Uint8Array(cap);
  let len = 0;
  let curByte = 0;
  let bitPos = 0;
  let low = 0;
  let high = 0xffffffff;
  let underflow = 0;

  function emitBit(bit) {
    curByte = ((curByte << 1) | bit) & 0xff;
    bitPos++;
    if (bitPos === 8) {
      if (len >= cap) {
        cap *= 2;
        const nb = new Uint8Array(cap);
        nb.set(buf);
        buf = nb;
      }
      buf[len++] = curByte;
      curByte = 0;
      bitPos = 0;
    }
  }

  function emitFollow(bit) {
    emitBit(bit);
    while (underflow > 0) {
      emitBit(bit ^ 1);
      underflow--;
    }
  }

  function encodeBit(prob, bit) {
    const range = high - low + 1;
    const mid = (low + Math.floor((range * (4096 - prob)) / 4096)) >>> 0;
    if (bit === 0) {
      high = (mid - 1) >>> 0;
    } else {
      low = mid >>> 0;
    }
    while (true) {
      if (high < AC_HALF) {
        emitFollow(0);
        low = (low << 1) >>> 0;
        high = ((high << 1) | 1) >>> 0;
      } else if (low >= AC_HALF) {
        emitFollow(1);
        low = ((low - AC_HALF) << 1) >>> 0;
        high = (((high - AC_HALF) << 1) | 1) >>> 0;
      } else if (low >= AC_QUARTER && high < AC_THREE_Q) {
        underflow++;
        low = ((low - AC_QUARTER) << 1) >>> 0;
        high = (((high - AC_QUARTER) << 1) | 1) >>> 0;
      } else {
        break;
      }
    }
  }

  const hist = new Uint8Array(8);
  const pArr = new Uint16Array(N_MODELS);
  let wordHash = 0;
  let colPos = 0;
  let matchActive = false;
  let matchPtr = 0;
  let matchLen = 0;

  for (let pos = 0; pos < n; pos++) {
    if (pos >= 4) {
      const h4 = hashBytes(hist, 4, 0) & (MATCH_TAB_SIZE - 1);
      const prev = m.matchTab[h4];
      m.matchTab[h4] = pos + 1;
      if (!matchActive && prev !== 0) {
        const mp = prev - 1;
        if (mp >= 4 && pos > mp && pos - mp < MATCH_WINDOW) {
          if (
            input[mp - 1] === hist[0] &&
            input[mp - 2] === hist[1] &&
            input[mp - 3] === hist[2] &&
            input[mp - 4] === hist[3]
          ) {
            matchActive = true;
            matchPtr = mp;
            matchLen = 4;
          }
        }
      }
    }

    const byteVal = input[pos];
    let c0 = 1;
    const h2Base = hashBytes(hist, 2, 0);
    const h3Base = hashBytes(hist, 3, 0);
    const h4Base = hashBytes(hist, 4, 0);
    const h6Base = hashBytes(hist, 6, 0);
    const s2Base = (hist[1] << 8) | hist[3];
    const clsBase =
      byteClass(hist[0]) |
      (byteClass(hist[1]) << 3) |
      (byteClass(hist[2]) << 6) |
      (byteClass(hist[3]) << 9);

    for (let b = 7; b >= 0; b--) {
      const bit = (byteVal >>> b) & 1;
      const i0 = c0;
      const i1 = (hist[0] << 8) | c0;
      const i2 = hash32(h2Base, c0) & (TAB_BITS_19 - 1);
      const i3 = hash32(h3Base, c0) & (TAB_BITS_20 - 1);
      const i4 = hash32(h4Base, c0) & (TAB_BITS_20 - 1);
      const i6 = hash32(h6Base, c0) & (TAB_BITS_20 - 1);
      const iw = hash32(wordHash, c0) & (TAB_BITS_19 - 1);
      const isIdx =
        hash32((hist[1] << 8) | (colPos & 0x3f), c0) & (TAB_BITS_18 - 1);
      const is2 = hash32(s2Base, c0) & (TAB_BITS_18 - 1);
      const ic = hash32(clsBase, c0) & (TAB_BITS_18 - 1);

      pArr[0] = stateProb(m.t0[i0]);
      pArr[1] = stateProb(m.t1[i1]);
      pArr[2] = stateProb(m.t2[i2]);
      pArr[3] = stateProb(m.t3[i3]);
      pArr[4] = stateProb(m.t4[i4]);
      pArr[5] = stateProb(m.t6[i6]);
      pArr[6] = stateProb(m.tw[iw]);
      pArr[7] = stateProb(m.ts[isIdx]);
      pArr[8] = stateProb(m.ts2[is2]);
      pArr[9] = stateProb(m.tc[ic]);

      let mPred = 0;
      if (matchActive) {
        mPred = (input[matchPtr] >>> b) & 1;
        const boost = Math.min(1950, 400 + matchLen * 180);
        pArr[10] = mPred ? 2048 + boost : 2048 - boost;
      } else {
        pArr[10] = 2048;
      }

      const wBase = (((hist[0] & 0xe0) << 3) | c0) * N_MODELS;
      let sum = 0;
      for (let k = 0; k < N_MODELS; k++) {
        sum += m.weights[wBase + k] * STRETCH_TAB[pArr[k]];
      }
      const logit = Math.max(-2048, Math.min(2047, Math.floor(sum / 2048)));
      const pMix = SQUASH_TAB[logit + 2048];

      const sseIdx = (c0 << 5) | (pMix >>> 7);
      const pSse = stateProb(m.sse[sseIdx]);
      const pFinal = Math.max(1, Math.min(4095, (pMix + 3 * pSse) >>> 2));

      encodeBit(pFinal, bit);

      stateUpdate(m.t0, i0, bit);
      stateUpdate(m.t1, i1, bit);
      stateUpdate(m.t2, i2, bit);
      stateUpdate(m.t3, i3, bit);
      stateUpdate(m.t4, i4, bit);
      stateUpdate(m.t6, i6, bit);
      stateUpdate(m.tw, iw, bit);
      stateUpdate(m.ts, isIdx, bit);
      stateUpdate(m.ts2, is2, bit);
      stateUpdate(m.tc, ic, bit);
      stateUpdate(m.sse, sseIdx, bit);

      const err = (bit ? 4096 : 0) - pMix;
      for (let k = 0; k < N_MODELS; k++) {
        const prod = err * STRETCH_TAB[pArr[k]];
        const delta = Math.floor(prod / 65536);
        let w = m.weights[wBase + k] + delta;
        if (w < -32768) w = -32768;
        if (w > 32768) w = 32768;
        m.weights[wBase + k] = w;
      }

      if (matchActive && bit !== mPred) {
        matchActive = false;
        matchLen = 0;
      }
      c0 = (c0 << 1) | bit;
    }

    if (matchActive) {
      matchPtr++;
      if (matchLen < 64) matchLen++;
      if (matchPtr >= pos) matchActive = false;
    }

    hist[7] = hist[6];
    hist[6] = hist[5];
    hist[5] = hist[4];
    hist[4] = hist[3];
    hist[3] = hist[2];
    hist[2] = hist[1];
    hist[1] = hist[0];
    hist[0] = byteVal;

    wordHash = isWordByte(byteVal)
      ? (Math.imul(wordHash, 1315423911) + byteVal) >>> 0
      : 0;
    colPos = byteVal === 10 ? 0 : colPos + 1;
  }

  underflow++;
  emitFollow(low < AC_QUARTER ? 0 : 1);
  while (bitPos > 0) emitBit(0);
  return buf.subarray(0, len);
}

export function cmixDecompress(payload, outLen) {
  if (outLen === 0) return new Uint8Array(0);
  const m = createCmixModel();
  const out = new Uint8Array(outLen);
  const inLen = payload.length;
  let bytePos = 0;
  let bitPos = 0;
  let curByte = 0;

  function nextBit() {
    if (bitPos === 0) {
      curByte = bytePos < inLen ? payload[bytePos++] : 0;
      bitPos = 8;
    }
    bitPos--;
    return (curByte >>> bitPos) & 1;
  }

  let low = 0;
  let high = 0xffffffff;
  let code = 0;
  for (let i = 0; i < 32; i++) {
    code = ((code << 1) | nextBit()) >>> 0;
  }

  function decodeBit(prob) {
    const range = high - low + 1;
    const mid = (low + Math.floor((range * (4096 - prob)) / 4096)) >>> 0;
    let bit;
    if (code < mid) {
      bit = 0;
      high = (mid - 1) >>> 0;
    } else {
      bit = 1;
      low = mid >>> 0;
    }
    while (true) {
      if (high < AC_HALF) {
        low = (low << 1) >>> 0;
        high = ((high << 1) | 1) >>> 0;
        code = ((code << 1) | nextBit()) >>> 0;
      } else if (low >= AC_HALF) {
        low = ((low - AC_HALF) << 1) >>> 0;
        high = (((high - AC_HALF) << 1) | 1) >>> 0;
        code = (((code - AC_HALF) << 1) | nextBit()) >>> 0;
      } else if (low >= AC_QUARTER && high < AC_THREE_Q) {
        low = ((low - AC_QUARTER) << 1) >>> 0;
        high = (((high - AC_QUARTER) << 1) | 1) >>> 0;
        code = (((code - AC_QUARTER) << 1) | nextBit()) >>> 0;
      } else {
        break;
      }
    }
    return bit;
  }

  const hist = new Uint8Array(8);
  const pArr = new Uint16Array(N_MODELS);
  let wordHash = 0;
  let colPos = 0;
  let matchActive = false;
  let matchPtr = 0;
  let matchLen = 0;

  for (let pos = 0; pos < outLen; pos++) {
    if (pos >= 4) {
      const h4 = hashBytes(hist, 4, 0) & (MATCH_TAB_SIZE - 1);
      const prev = m.matchTab[h4];
      m.matchTab[h4] = pos + 1;
      if (!matchActive && prev !== 0) {
        const mp = prev - 1;
        if (mp >= 4 && pos > mp && pos - mp < MATCH_WINDOW) {
          if (
            out[mp - 1] === hist[0] &&
            out[mp - 2] === hist[1] &&
            out[mp - 3] === hist[2] &&
            out[mp - 4] === hist[3]
          ) {
            matchActive = true;
            matchPtr = mp;
            matchLen = 4;
          }
        }
      }
    }

    let c0 = 1;
    const h2Base = hashBytes(hist, 2, 0);
    const h3Base = hashBytes(hist, 3, 0);
    const h4Base = hashBytes(hist, 4, 0);
    const h6Base = hashBytes(hist, 6, 0);
    const s2Base = (hist[1] << 8) | hist[3];
    const clsBase =
      byteClass(hist[0]) |
      (byteClass(hist[1]) << 3) |
      (byteClass(hist[2]) << 6) |
      (byteClass(hist[3]) << 9);

    for (let b = 7; b >= 0; b--) {
      const i0 = c0;
      const i1 = (hist[0] << 8) | c0;
      const i2 = hash32(h2Base, c0) & (TAB_BITS_19 - 1);
      const i3 = hash32(h3Base, c0) & (TAB_BITS_20 - 1);
      const i4 = hash32(h4Base, c0) & (TAB_BITS_20 - 1);
      const i6 = hash32(h6Base, c0) & (TAB_BITS_20 - 1);
      const iw = hash32(wordHash, c0) & (TAB_BITS_19 - 1);
      const isIdx =
        hash32((hist[1] << 8) | (colPos & 0x3f), c0) & (TAB_BITS_18 - 1);
      const is2 = hash32(s2Base, c0) & (TAB_BITS_18 - 1);
      const ic = hash32(clsBase, c0) & (TAB_BITS_18 - 1);

      pArr[0] = stateProb(m.t0[i0]);
      pArr[1] = stateProb(m.t1[i1]);
      pArr[2] = stateProb(m.t2[i2]);
      pArr[3] = stateProb(m.t3[i3]);
      pArr[4] = stateProb(m.t4[i4]);
      pArr[5] = stateProb(m.t6[i6]);
      pArr[6] = stateProb(m.tw[iw]);
      pArr[7] = stateProb(m.ts[isIdx]);
      pArr[8] = stateProb(m.ts2[is2]);
      pArr[9] = stateProb(m.tc[ic]);

      let mPred = 0;
      if (matchActive) {
        mPred = (out[matchPtr] >>> b) & 1;
        const boost = Math.min(1950, 400 + matchLen * 180);
        pArr[10] = mPred ? 2048 + boost : 2048 - boost;
      } else {
        pArr[10] = 2048;
      }

      const wBase = (((hist[0] & 0xe0) << 3) | c0) * N_MODELS;
      let sum = 0;
      for (let k = 0; k < N_MODELS; k++) {
        sum += m.weights[wBase + k] * STRETCH_TAB[pArr[k]];
      }
      const logit = Math.max(-2048, Math.min(2047, Math.floor(sum / 2048)));
      const pMix = SQUASH_TAB[logit + 2048];

      const sseIdx = (c0 << 5) | (pMix >>> 7);
      const pSse = stateProb(m.sse[sseIdx]);
      const pFinal = Math.max(1, Math.min(4095, (pMix + 3 * pSse) >>> 2));

      const bit = decodeBit(pFinal);

      stateUpdate(m.t0, i0, bit);
      stateUpdate(m.t1, i1, bit);
      stateUpdate(m.t2, i2, bit);
      stateUpdate(m.t3, i3, bit);
      stateUpdate(m.t4, i4, bit);
      stateUpdate(m.t6, i6, bit);
      stateUpdate(m.tw, iw, bit);
      stateUpdate(m.ts, isIdx, bit);
      stateUpdate(m.ts2, is2, bit);
      stateUpdate(m.tc, ic, bit);
      stateUpdate(m.sse, sseIdx, bit);

      const err = (bit ? 4096 : 0) - pMix;
      for (let k = 0; k < N_MODELS; k++) {
        const prod = err * STRETCH_TAB[pArr[k]];
        const delta = Math.floor(prod / 65536);
        let w = m.weights[wBase + k] + delta;
        if (w < -32768) w = -32768;
        if (w > 32768) w = 32768;
        m.weights[wBase + k] = w;
      }

      if (matchActive && bit !== mPred) {
        matchActive = false;
        matchLen = 0;
      }
      c0 = (c0 << 1) | bit;
    }

    const byteVal = c0 & 0xff;
    out[pos] = byteVal;

    if (matchActive) {
      matchPtr++;
      if (matchLen < 64) matchLen++;
      if (matchPtr >= pos) matchActive = false;
    }

    hist[7] = hist[6];
    hist[6] = hist[5];
    hist[5] = hist[4];
    hist[4] = hist[3];
    hist[3] = hist[2];
    hist[2] = hist[1];
    hist[1] = hist[0];
    hist[0] = byteVal;

    wordHash = isWordByte(byteVal)
      ? (Math.imul(wordHash, 1315423911) + byteVal) >>> 0
      : 0;
    colPos = byteVal === 10 ? 0 : colPos + 1;
  }

  return out;
}

// ---------------------------------------------------------------------------
// Invertible Transforms (Bit-Compatible with transforms.py)
// ---------------------------------------------------------------------------

function concatU8(parts) {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

export function deltaForward(data, stride = 1, xorMode = false) {
  const n = data.length;
  const out = new Uint8Array(2 + n);
  out[0] = stride;
  out[1] = xorMode ? 1 : 0;
  out.set(data.subarray(0, Math.min(stride, n)), 2);
  if (xorMode) {
    for (let i = stride; i < n; i++) out[2 + i] = data[i] ^ data[i - stride];
  } else {
    for (let i = stride; i < n; i++)
      out[2 + i] = (data[i] - data[i - stride]) & 0xff;
  }
  return out;
}

export function deltaInverse(payload) {
  const stride = payload[0];
  const xorMode = Boolean(payload[1]);
  const n = payload.length - 2;
  const out = new Uint8Array(n);
  const init = Math.min(stride, n);
  out.set(payload.subarray(2, 2 + init), 0);
  if (xorMode) {
    for (let i = stride; i < n; i++) out[i] = payload[2 + i] ^ out[i - stride];
  } else {
    for (let i = stride; i < n; i++)
      out[i] = (out[i - stride] + payload[2 + i]) & 0xff;
  }
  return out;
}

export function bestDeltaCandidate(data) {
  if (data.length < 64) return null;
  const sample = data.subarray(0, Math.min(data.length, 16384));
  let bestScore = shannonEntropy(sample) - 0.15;
  let bestCfg = null;
  for (const stride of [1, 2, 4, 8]) {
    if (sample.length <= stride * 2) continue;
    for (const xorMode of [false, true]) {
      const cand = deltaForward(sample, stride, xorMode).subarray(2);
      const ent = shannonEntropy(cand);
      if (ent < bestScore) {
        bestScore = ent;
        bestCfg = [stride, xorMode];
      }
    }
  }
  return bestCfg ? deltaForward(data, bestCfg[0], bestCfg[1]) : null;
}

function bwtBlockForward(data) {
  const n = data.length;
  if (n === 0) return [new Uint8Array(0), 0];
  if (n === 1) return [data.slice(), 0];

  const alphabet = Math.max(256, n);
  let sa = new Uint32Array(n);
  let rk = new Uint32Array(n);
  let tmp = new Uint32Array(n);
  const cnt = new Uint32Array(alphabet);

  for (let i = 0; i < n; i++) {
    rk[i] = data[i];
    cnt[rk[i]]++;
  }
  for (let i = 1; i < 256; i++) cnt[i] += cnt[i - 1];
  for (let i = n; i > 0; i--) {
    const idx = i - 1;
    sa[--cnt[rk[idx]]] = idx;
  }
  tmp[sa[0]] = 0;
  let classes = 1;
  for (let i = 1; i < n; i++) {
    if (rk[sa[i]] !== rk[sa[i - 1]]) classes++;
    tmp[sa[i]] = classes - 1;
  }
  [rk, tmp] = [tmp, rk];

  for (let k = 1; k < n && classes < n; k <<= 1) {
    for (let i = 0; i < n; i++) {
      const p = sa[i];
      tmp[i] = p >= k ? p - k : p + n - k;
    }
    cnt.fill(0, 0, classes);
    for (let i = 0; i < n; i++) cnt[rk[tmp[i]]]++;
    for (let i = 1; i < classes; i++) cnt[i] += cnt[i - 1];
    for (let i = n; i > 0; i--) {
      const idx = tmp[i - 1];
      sa[--cnt[rk[idx]]] = idx;
    }
    tmp[sa[0]] = 0;
    classes = 1;
    for (let i = 1; i < n; i++) {
      const cur1 = rk[sa[i]];
      const prev1 = rk[sa[i - 1]];
      const cur2 = rk[(sa[i] + k) % n];
      const prev2 = rk[(sa[i - 1] + k) % n];
      if (cur1 !== prev1 || cur2 !== prev2) classes++;
      tmp[sa[i]] = classes - 1;
    }
    [rk, tmp] = [tmp, rk];
  }

  const out = new Uint8Array(n);
  let prim = 0;
  for (let i = 0; i < n; i++) {
    const p = sa[i];
    if (p === 0) {
      prim = i;
      out[i] = data[n - 1];
    } else {
      out[i] = data[p - 1];
    }
  }
  return [out, prim];
}

function bwtBlockInverse(data, primaryIdx) {
  const n = data.length;
  if (n === 0) return new Uint8Array(0);
  if (n === 1) return data.slice();
  const count = new Uint32Array(256);
  for (let i = 0; i < n; i++) count[data[i]]++;
  const start = new Uint32Array(256);
  let sum = 0;
  for (let c = 0; c < 256; c++) {
    start[c] = sum;
    sum += count[c];
  }
  const lf = new Uint32Array(n);
  for (let i = 0; i < n; i++) lf[start[data[i]]++] = i;
  const out = new Uint8Array(n);
  let p = primaryIdx;
  for (let i = 0; i < n; i++) {
    p = lf[p];
    out[i] = data[p];
  }
  return out;
}

function mtfRle0Forward(data) {
  const table = new Uint8Array(256);
  for (let i = 0; i < 256; i++) table[i] = i;
  const out = [];
  let zeroRun = 0;

  function flushZeros() {
    let k = zeroRun;
    while (k > 0) {
      k -= 1;
      out.push(k & 1);
      k >>>= 1;
    }
    zeroRun = 0;
  }

  for (let i = 0; i < data.length; i++) {
    const byte = data[i];
    let idx = 0;
    while (table[idx] !== byte) idx++;
    if (idx !== 0) {
      for (let j = idx; j > 0; j--) table[j] = table[j - 1];
      table[0] = byte;
    }
    if (idx === 0) {
      zeroRun++;
    } else {
      if (zeroRun > 0) flushZeros();
      if (idx < 254) {
        out.push(idx + 1);
      } else {
        out.push(255, idx - 254);
      }
    }
  }
  if (zeroRun > 0) flushZeros();
  return new Uint8Array(out);
}

function mtfRle0Inverse(data, expectedLen) {
  const table = new Uint8Array(256);
  for (let i = 0; i < 256; i++) table[i] = i;
  const out = new Uint8Array(expectedLen);
  let outPos = 0;
  let i = 0;
  while (i < data.length) {
    const b = data[i];
    if (b <= 1) {
      let run = 0;
      let weight = 1;
      while (i < data.length && data[i] <= 1) {
        run += (data[i] + 1) * weight;
        weight *= 2;
        i++;
      }
      const val = table[0];
      out.fill(val, outPos, outPos + run);
      outPos += run;
      continue;
    }
    let idx;
    if (b < 255) {
      idx = b - 1;
      i++;
    } else {
      idx = 254 + data[i + 1];
      i += 2;
    }
    const val = table[idx];
    for (let j = idx; j > 0; j--) table[j] = table[j - 1];
    table[0] = val;
    out[outPos++] = val;
  }
  return out;
}

export function bwtMtfForward(data, chunkSize = 262144) {
  const n = data.length;
  const parts = [encodeUvarint(n)];
  let pos = 0;
  while (pos < n) {
    const blk = data.subarray(pos, Math.min(n, pos + chunkSize));
    const [bwtBytes, prim] = bwtBlockForward(blk);
    const rleBytes = mtfRle0Forward(bwtBytes);
    parts.push(
      encodeUvarint(blk.length),
      encodeUvarint(prim),
      encodeUvarint(rleBytes.length),
      rleBytes,
    );
    pos += blk.length;
  }
  return concatU8(parts);
}

export function bwtMtfInverse(payload) {
  let [origLen, off] = decodeUvarint(payload, 0);
  const out = new Uint8Array(origLen);
  let outPos = 0;
  while (outPos < origLen) {
    let blkLen, prim, rleLen;
    [blkLen, off] = decodeUvarint(payload, off);
    [prim, off] = decodeUvarint(payload, off);
    [rleLen, off] = decodeUvarint(payload, off);
    const rleBytes = payload.subarray(off, off + rleLen);
    off += rleLen;
    const bwtBytes = mtfRle0Inverse(rleBytes, blkLen);
    const inv = bwtBlockInverse(bwtBytes, prim);
    out.set(inv, outPos);
    outPos += blkLen;
  }
  return out;
}

function splitByteLines(data, sep) {
  const parts = [];
  let start = 0;
  for (let i = 0; i < data.length; i++) {
    if (data[i] === sep) {
      parts.push(data.subarray(start, i));
      start = i + 1;
    }
  }
  parts.push(data.subarray(start));
  return parts;
}

export function columnarForward(data) {
  if (data.length < 256 || !data.includes(10)) return null;
  const lines = splitByteLines(data, 10);
  if (lines.length < 8) return null;

  const sampleLimit = Math.min(lines.length, 64);
  let bestDelim = null;
  let bestScore = 0;
  for (const cand of [44, 9, 124, 34, 32, 59]) {
    const counts = [];
    for (let i = 0; i < sampleLimit; i++) {
      const ln = lines[i];
      if (ln.length === 0) continue;
      let c = 1;
      for (let j = 0; j < ln.length; j++) if (ln[j] === cand) c++;
      counts.push(c);
    }
    if (counts.length === 0) continue;
    const avg = counts.reduce((a, b) => a + b, 0) / counts.length;
    if (avg < 2.5) continue;
    const freq = new Map();
    let modeCnt = 0;
    for (const c of counts) {
      const v = (freq.get(c) || 0) + 1;
      freq.set(c, v);
      if (v > modeCnt) modeCnt = v;
    }
    const consistency = modeCnt / counts.length;
    const score = consistency * Math.min(avg, 32);
    if (consistency >= 0.45 && score > bestScore) {
      bestScore = score;
      bestDelim = cand;
    }
  }
  if (bestDelim === null) return null;

  const rows = lines.map((ln) => splitByteLines(ln, bestDelim));
  const colCounts = rows.map((r) => r.length);
  let maxCols = 0;
  for (const c of colCounts) if (c > maxCols) maxCols = c;
  if (maxCols < 2) return null;

  const runs = [];
  let curVal = colCounts[0];
  let run = 1;
  for (let i = 1; i < colCounts.length; i++) {
    if (colCounts[i] === curVal) run++;
    else {
      runs.push([curVal, run]);
      curVal = colCounts[i];
      run = 1;
    }
  }
  runs.push([curVal, run]);

  const parts = [
    new Uint8Array([bestDelim]),
    encodeUvarint(rows.length),
    encodeUvarint(maxCols),
    encodeUvarint(runs.length),
  ];
  for (const [val, rep] of runs) {
    parts.push(encodeUvarint(val), encodeUvarint(rep));
  }

  const nl = new Uint8Array([10]);
  for (let c = 0; c < maxCols; c++) {
    let first = true;
    for (let r = 0; r < rows.length; r++) {
      if (rows[r].length > c) {
        if (!first) parts.push(nl);
        parts.push(rows[r][c]);
        first = false;
      }
    }
    if (c + 1 < maxCols) parts.push(nl);
  }
  return concatU8(parts);
}

export function columnarInverse(payload) {
  const delim = payload[0];
  let nRows, maxCols, nRuns, off;
  [nRows, off] = decodeUvarint(payload, 1);
  [maxCols, off] = decodeUvarint(payload, off);
  [nRuns, off] = decodeUvarint(payload, off);
  const colCounts = new Uint32Array(nRows);
  let rPos = 0;
  for (let i = 0; i < nRuns; i++) {
    let val, rep;
    [val, off] = decodeUvarint(payload, off);
    [rep, off] = decodeUvarint(payload, off);
    for (let k = 0; k < rep; k++) colCounts[rPos++] = val;
  }
  const fields = splitByteLines(payload.subarray(off), 10);
  const rows = Array.from({ length: nRows }, () => []);
  let fIdx = 0;
  for (let c = 0; c < maxCols; c++) {
    for (let r = 0; r < nRows; r++) {
      if (colCounts[r] > c) rows[r].push(fields[fIdx++]);
    }
  }
  const parts = [];
  const dArr = new Uint8Array([delim]);
  const nl = new Uint8Array([10]);
  for (let r = 0; r < nRows; r++) {
    if (r > 0) parts.push(nl);
    for (let c = 0; c < rows[r].length; c++) {
      if (c > 0) parts.push(dArr);
      parts.push(rows[r][c]);
    }
  }
  return concatU8(parts);
}

export function bcjForward(data) {
  const n = data.length;
  if (n < 5) return data;
  const buf = data.slice();
  const limit = n - 5;
  let i = 0;
  while (i <= limit) {
    const op = buf[i];
    if (op === 0xe8 || op === 0xe9) {
      const val =
        (buf[i + 1] |
          (buf[i + 2] << 8) |
          (buf[i + 3] << 16) |
          (buf[i + 4] << 24)) >>>
        0;
      const nv = (val + i + 5) >>> 0;
      buf[i + 1] = nv & 0xff;
      buf[i + 2] = (nv >>> 8) & 0xff;
      buf[i + 3] = (nv >>> 16) & 0xff;
      buf[i + 4] = (nv >>> 24) & 0xff;
      i += 5;
    } else {
      i++;
    }
  }
  return buf;
}

export function bcjInverse(data) {
  const n = data.length;
  if (n < 5) return data;
  const buf = data.slice();
  const limit = n - 5;
  let i = 0;
  while (i <= limit) {
    const op = buf[i];
    if (op === 0xe8 || op === 0xe9) {
      const val =
        (buf[i + 1] |
          (buf[i + 2] << 8) |
          (buf[i + 3] << 16) |
          (buf[i + 4] << 24)) >>>
        0;
      const nv = (val - i - 5) >>> 0;
      buf[i + 1] = nv & 0xff;
      buf[i + 2] = (nv >>> 8) & 0xff;
      buf[i + 3] = (nv >>> 16) & 0xff;
      buf[i + 4] = (nv >>> 24) & 0xff;
      i += 5;
    } else {
      i++;
    }
  }
  return buf;
}

function pred2Encode(data, ws) {
  const nWords = Math.floor(data.length / ws);
  const tailLen = data.length - nWords * ws;
  const tailVar = encodeUvarint(tailLen);
  const out = new Uint8Array(1 + tailVar.length + data.length);
  out[0] = ws;
  out.set(tailVar, 1);
  const bodyOff = 1 + tailVar.length;
  const dvIn = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const dvOut = new DataView(out.buffer, out.byteOffset, out.byteLength);

  if (ws === 2) {
    let p1 = 0,
      p2 = 0;
    for (let i = 0; i < nWords; i++) {
      const v = dvIn.getUint16(i * 2, true);
      const d = i < 2 ? v : (v - ((2 * p1 - p2) & 0xffff)) & 0xffff;
      dvOut.setUint16(bodyOff + i * 2, d, true);
      p2 = p1;
      p1 = v;
    }
  } else {
    let p1 = 0,
      p2 = 0;
    for (let i = 0; i < nWords; i++) {
      const v = dvIn.getUint32(i * 4, true);
      const pred = (Math.imul(2, p1) - p2) >>> 0;
      const d = i < 2 ? v : (v - pred) >>> 0;
      dvOut.setUint32(bodyOff + i * 4, d, true);
      p2 = p1;
      p1 = v;
    }
  }
  if (tailLen > 0) {
    out.set(data.subarray(nWords * ws), bodyOff + nWords * ws);
  }
  return out;
}

export function pred2Forward(data) {
  if (data.length < 64) return null;
  const sLen = Math.min(data.length, 16384);
  const sample = data.subarray(0, sLen - (sLen % 4));
  if (sample.length < 32) return null;
  let bestEnt = shannonEntropy(sample) - 0.35;
  let bestWs = null;
  for (const ws of [4, 2]) {
    const encSample = pred2Encode(sample, ws).subarray(2);
    const ent = shannonEntropy(encSample);
    if (ent < bestEnt) {
      bestEnt = ent;
      bestWs = ws;
    }
  }
  return bestWs ? pred2Encode(data, bestWs) : null;
}

export function pred2Inverse(payload) {
  const ws = payload[0];
  const [tailLen, off] = decodeUvarint(payload, 1);
  const bodyLen = payload.length - off - tailLen;
  const nWords = Math.floor(bodyLen / ws);
  const out = new Uint8Array(bodyLen + tailLen);
  const dvIn = new DataView(payload.buffer, payload.byteOffset + off, bodyLen);
  const dvOut = new DataView(out.buffer, out.byteOffset, bodyLen);

  if (ws === 2) {
    let p1 = 0,
      p2 = 0;
    for (let i = 0; i < nWords; i++) {
      const d = dvIn.getUint16(i * 2, true);
      const v = i < 2 ? d : (((2 * p1 - p2) & 0xffff) + d) & 0xffff;
      dvOut.setUint16(i * 2, v, true);
      p2 = p1;
      p1 = v;
    }
  } else {
    let p1 = 0,
      p2 = 0;
    for (let i = 0; i < nWords; i++) {
      const d = dvIn.getUint32(i * 4, true);
      const pred = (Math.imul(2, p1) - p2) >>> 0;
      const v = i < 2 ? d : (pred + d) >>> 0;
      dvOut.setUint32(i * 4, v, true);
      p2 = p1;
      p1 = v;
    }
  }
  if (tailLen > 0) {
    out.set(payload.subarray(off + bodyLen), bodyLen);
  }
  return out;
}

function toSigned(v, bits) {
  if (bits === 8) return (v << 24) >> 24;
  if (bits === 16) return (v << 16) >> 16;
  return v | 0;
}

function cdf53ForwardStep(arr, bits, mask) {
  const n = arr.length;
  const le = (n + 1) >> 1;
  const lo = n >> 1;
  const even = new Array(le);
  const odd = new Array(lo);
  for (let i = 0; i < le; i++) even[i] = arr[i * 2];
  for (let i = 0; i < lo; i++) odd[i] = arr[i * 2 + 1];

  const d = new Array(lo);
  for (let i = 0; i < lo; i++) {
    const left = toSigned(even[i], bits);
    const right = i + 1 < le ? toSigned(even[i + 1], bits) : left;
    const pred = Math.floor((left + right) / 2);
    d[i] = (odd[i] - pred) & mask;
    if (bits === 32) d[i] = d[i] >>> 0;
  }
  const s = new Array(le);
  for (let i = 0; i < le; i++) {
    const dl =
      i > 0 ? toSigned(d[i - 1], bits) : lo > 0 ? toSigned(d[0], bits) : 0;
    const dr =
      i < lo ? toSigned(d[i], bits) : lo > 0 ? toSigned(d[lo - 1], bits) : 0;
    const upd = Math.floor((dl + dr + 2) / 4);
    s[i] = (even[i] + upd) & mask;
    if (bits === 32) s[i] = s[i] >>> 0;
  }
  return [s, d];
}

function cdf53InverseStep(s, d, bits, mask) {
  const le = s.length;
  const lo = d.length;
  const even = new Array(le);
  for (let i = 0; i < le; i++) {
    const dl =
      i > 0 ? toSigned(d[i - 1], bits) : lo > 0 ? toSigned(d[0], bits) : 0;
    const dr =
      i < lo ? toSigned(d[i], bits) : lo > 0 ? toSigned(d[lo - 1], bits) : 0;
    const upd = Math.floor((dl + dr + 2) / 4);
    even[i] = (s[i] - upd) & mask;
    if (bits === 32) even[i] = even[i] >>> 0;
  }
  const out = new Array(le + lo);
  for (let i = 0; i < le; i++) out[i * 2] = even[i];
  for (let i = 0; i < lo; i++) {
    const left = toSigned(even[i], bits);
    const right = i + 1 < le ? toSigned(even[i + 1], bits) : left;
    const pred = Math.floor((left + right) / 2);
    let val = (d[i] + pred) & mask;
    if (bits === 32) val = val >>> 0;
    out[i * 2 + 1] = val;
  }
  return out;
}

function readWords(data, ws, nWords) {
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const arr = new Array(nWords);
  if (ws === 1) for (let i = 0; i < nWords; i++) arr[i] = data[i];
  else if (ws === 2)
    for (let i = 0; i < nWords; i++) arr[i] = dv.getUint16(i * 2, true);
  else for (let i = 0; i < nWords; i++) arr[i] = dv.getUint32(i * 4, true);
  return arr;
}

function writeWords(arr, ws, out, byteOff) {
  const dv = new DataView(
    out.buffer,
    out.byteOffset + byteOff,
    arr.length * ws,
  );
  if (ws === 1) for (let i = 0; i < arr.length; i++) out[byteOff + i] = arr[i];
  else if (ws === 2)
    for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, arr[i], true);
  else for (let i = 0; i < arr.length; i++) dv.setUint32(i * 4, arr[i], true);
}

export function midoutEncodeWs(data, ws, maxLevels = 4) {
  const bits = ws * 8;
  const mask = bits === 32 ? 0xffffffff : (1 << bits) - 1;
  const nWords = Math.floor(data.length / ws);
  const tailLen = data.length - nWords * ws;
  let curr = readWords(data, ws, nWords);
  const details = [];
  for (let l = 0; l < maxLevels; l++) {
    if (curr.length < 4) break;
    const [s, d] = cdf53ForwardStep(curr, bits, mask);
    details.push(d);
    curr = s;
  }
  const nwVar = encodeUvarint(nWords);
  const tlVar = encodeUvarint(tailLen);
  const out = new Uint8Array(2 + nwVar.length + tlVar.length + data.length);
  out[0] = ws;
  out[1] = details.length;
  out.set(nwVar, 2);
  out.set(tlVar, 2 + nwVar.length);
  let pos = 2 + nwVar.length + tlVar.length;
  writeWords(curr, ws, out, pos);
  pos += curr.length * ws;
  for (let i = details.length - 1; i >= 0; i--) {
    writeWords(details[i], ws, out, pos);
    pos += details[i].length * ws;
  }
  if (tailLen > 0) out.set(data.subarray(nWords * ws), pos);
  return out;
}

export function midoutForward(data) {
  if (data.length < 64) return null;
  const sLen = Math.min(data.length, 16384);
  const sample = data.subarray(0, sLen - (sLen % 4));
  if (sample.length < 32) return null;
  let bestEnt = shannonEntropy(sample) - 0.15;
  let bestWs = null;
  for (const ws of [4, 2, 1]) {
    const enc = midoutEncodeWs(sample, ws);
    const ent = shannonEntropy(enc.subarray(4));
    if (ent < bestEnt) {
      bestEnt = ent;
      bestWs = ws;
    }
  }
  return bestWs ? midoutEncodeWs(data, bestWs) : null;
}

export function midoutInverse(payload) {
  const ws = payload[0];
  const levels = payload[1];
  let nWords, tailLen, off;
  [nWords, off] = decodeUvarint(payload, 2);
  [tailLen, off] = decodeUvarint(payload, off);
  const bits = ws * 8;
  const mask = bits === 32 ? 0xffffffff : (1 << bits) - 1;
  const lengths = [];
  let curLen = nWords;
  for (let i = 0; i < levels; i++) {
    lengths.push(curLen >> 1);
    curLen = (curLen + 1) >> 1;
  }
  let curr = readWords(payload.subarray(off, off + curLen * ws), ws, curLen);
  off += curLen * ws;
  for (let i = levels - 1; i >= 0; i--) {
    const lo = lengths[i];
    const d = readWords(payload.subarray(off, off + lo * ws), ws, lo);
    off += lo * ws;
    curr = cdf53InverseStep(curr, d, bits, mask);
  }
  const out = new Uint8Array(nWords * ws + tailLen);
  writeWords(curr, ws, out, 0);
  if (tailLen > 0) out.set(payload.subarray(off), nWords * ws);
  return out;
}

function slotUpdate(tab, idx, val) {
  const st = tab[idx];
  if (st >>> 16 === 0) {
    tab[idx] = 0x010000 | val;
  } else {
    const p1 = st & 0xff;
    if (p1 !== val) {
      tab[idx] = 0x030000 | (p1 << 8) | val;
    }
  }
}

function collectPreds(c1, c2, c3, c4, cw, hist, wordHash, cands, seen) {
  const i1 = hist[0];
  const i2 = (hist[1] << 8) | hist[0];
  const i3 = hashBytes(hist, 3, 0) & (TAB_BITS_18 - 1);
  const i4 = hashBytes(hist, 4, 0) & (TAB_BITS_19 - 1);
  const iw = hash32(wordHash, 0) & (TAB_BITS_18 - 1);
  const slots = [c4[i4], c3[i3], cw[iw], c2[i2], c1[i1]];
  let k = 0;
  for (let s = 0; s < 5; s++) {
    const st = slots[s];
    if (st >>> 16) {
      const p1 = st & 0xff;
      if (!seen[p1]) {
        seen[p1] = 1;
        cands[k++] = p1;
      }
    }
  }
  for (let s = 0; s < 5; s++) {
    const st = slots[s];
    if (st >>> 16 >= 3) {
      const p2 = (st >>> 8) & 0xff;
      if (!seen[p2]) {
        seen[p2] = 1;
        cands[k++] = p2;
      }
    }
  }
  return k;
}

export function prankForward(data) {
  const n = data.length;
  const c1 = new Uint32Array(256);
  const c2 = new Uint32Array(65536);
  const c3 = new Uint32Array(TAB_BITS_18);
  const c4 = new Uint32Array(TAB_BITS_19);
  const cw = new Uint32Array(TAB_BITS_18);
  const mtf = new Uint8Array(256);
  for (let i = 0; i < 256; i++) mtf[i] = i;
  const hist = new Uint8Array(4);
  const cands = new Uint8Array(10);
  const seen = new Uint8Array(256);
  let wordHash = 0;
  let top1Hits = 0;
  let top3Hits = 0;
  const out = new Uint8Array(12 + n * 2 + 16);
  let outPos = 12;
  let zeroRun = 0;

  function flushZeros() {
    while (zeroRun > 0) {
      zeroRun -= 1;
      out[outPos++] = zeroRun & 1;
      zeroRun >>>= 1;
    }
  }

  for (let pos = 0; pos < n; pos++) {
    const actual = data[pos];
    seen.fill(0);
    const k = collectPreds(c1, c2, c3, c4, cw, hist, wordHash, cands, seen);
    let rank = -1;
    for (let j = 0; j < k; j++) {
      if (cands[j] === actual) {
        rank = j;
        break;
      }
    }
    if (rank < 0) {
      let r = k;
      for (let m = 0; m < 256; m++) {
        const sym = mtf[m];
        if (sym === actual) {
          rank = r;
          break;
        }
        if (!seen[sym]) r++;
      }
    }
    if (rank === 0) top1Hits++;
    if (rank < 3) top3Hits++;

    if (rank === 0) {
      zeroRun++;
    } else {
      if (zeroRun > 0) flushZeros();
      if (rank < 254) out[outPos++] = rank + 1;
      else {
        out[outPos++] = 255;
        out[outPos++] = rank - 254;
      }
    }

    const i1 = hist[0];
    const i2 = (hist[1] << 8) | hist[0];
    const i3 = hashBytes(hist, 3, 0) & (TAB_BITS_18 - 1);
    const i4 = hashBytes(hist, 4, 0) & (TAB_BITS_19 - 1);
    const iw = hash32(wordHash, 0) & (TAB_BITS_18 - 1);
    slotUpdate(c1, i1, actual);
    slotUpdate(c2, i2, actual);
    slotUpdate(c3, i3, actual);
    slotUpdate(c4, i4, actual);
    slotUpdate(cw, iw, actual);

    let idx = 0;
    while (mtf[idx] !== actual) idx++;
    if (idx > 0) {
      for (let j = idx; j > 0; j--) mtf[j] = mtf[j - 1];
      mtf[0] = actual;
    }
    hist[3] = hist[2];
    hist[2] = hist[1];
    hist[1] = hist[0];
    hist[0] = actual;
    wordHash = isWordByte(actual)
      ? (Math.imul(wordHash, 1315423911) + actual) >>> 0
      : 0;
  }
  if (zeroRun > 0) flushZeros();

  const dv = new DataView(out.buffer);
  dv.setUint32(0, n, true);
  dv.setUint32(4, top1Hits, true);
  dv.setUint32(8, top3Hits, true);
  return out.subarray(0, outPos);
}

export function prankInverse(payload) {
  const dv = new DataView(
    payload.buffer,
    payload.byteOffset,
    payload.byteLength,
  );
  const origLen = dv.getUint32(0, true);
  if (origLen === 0) return new Uint8Array(0);

  const c1 = new Uint32Array(256);
  const c2 = new Uint32Array(65536);
  const c3 = new Uint32Array(TAB_BITS_18);
  const c4 = new Uint32Array(TAB_BITS_19);
  const cw = new Uint32Array(TAB_BITS_18);
  const mtf = new Uint8Array(256);
  for (let i = 0; i < 256; i++) mtf[i] = i;
  const hist = new Uint8Array(4);
  const cands = new Uint8Array(10);
  const seen = new Uint8Array(256);
  let wordHash = 0;

  const out = new Uint8Array(origLen);
  let inPos = 12;
  let outPos = 0;
  let pendingZeros = 0;

  while (outPos < origLen) {
    let rank;
    if (pendingZeros > 0) {
      pendingZeros--;
      rank = 0;
    } else {
      const b = payload[inPos++];
      if (b <= 1) {
        let run = b + 1;
        let weight = 2;
        while (inPos < payload.length && payload[inPos] <= 1) {
          run += (payload[inPos++] + 1) * weight;
          weight *= 2;
        }
        pendingZeros = run - 1;
        rank = 0;
      } else if (b < 255) {
        rank = b - 1;
      } else {
        rank = 254 + payload[inPos++];
      }
    }

    seen.fill(0);
    const k = collectPreds(c1, c2, c3, c4, cw, hist, wordHash, cands, seen);
    let actual = 0;
    if (rank < k) {
      actual = cands[rank];
    } else {
      let r = k;
      for (let m = 0; m < 256; m++) {
        const sym = mtf[m];
        if (!seen[sym]) {
          if (r === rank) {
            actual = sym;
            break;
          }
          r++;
        }
      }
    }
    out[outPos++] = actual;

    const i1 = hist[0];
    const i2 = (hist[1] << 8) | hist[0];
    const i3 = hashBytes(hist, 3, 0) & (TAB_BITS_18 - 1);
    const i4 = hashBytes(hist, 4, 0) & (TAB_BITS_19 - 1);
    const iw = hash32(wordHash, 0) & (TAB_BITS_18 - 1);
    slotUpdate(c1, i1, actual);
    slotUpdate(c2, i2, actual);
    slotUpdate(c3, i3, actual);
    slotUpdate(c4, i4, actual);
    slotUpdate(cw, iw, actual);

    let idx = 0;
    while (mtf[idx] !== actual) idx++;
    if (idx > 0) {
      for (let j = idx; j > 0; j--) mtf[j] = mtf[j - 1];
      mtf[0] = actual;
    }
    hist[3] = hist[2];
    hist[2] = hist[1];
    hist[1] = hist[0];
    hist[0] = actual;
    wordHash = isWordByte(actual)
      ? (Math.imul(wordHash, 1315423911) + actual) >>> 0
      : 0;
  }
  return out;
}

export async function invertTransform(tid, payload) {
  if (tid === TRANSFORM_RAW) return payload;
  if (tid === TRANSFORM_DELTA) return deltaInverse(payload);
  if (tid === TRANSFORM_BWT) return bwtMtfInverse(payload);
  if (tid === TRANSFORM_COLUMNAR) return columnarInverse(payload);
  if (tid === TRANSFORM_BCJ) return bcjInverse(payload);
  if (tid === TRANSFORM_PRED2) return pred2Inverse(payload);
  if (tid === TRANSFORM_MIDOUT) return midoutInverse(payload);
  if (tid === TRANSFORM_PRANK) {
    if (_externalBackends?.prankInverse)
      return _externalBackends.prankInverse(payload);
    return prankInverse(payload);
  }
  throw new Error(`Unsupported transform ID in client engine: ${tid}`);
}

// ---------------------------------------------------------------------------
// High-Level BH01 Archive Compress & Decompress
// ---------------------------------------------------------------------------

async function compressBackend(cid, data) {
  if (cid === CODEC_STORE) return data;
  if (cid === CODEC_ZLIB) return zlibCompress(data);
  if (cid === CODEC_CMIX) {
    if (_externalBackends?.cmixCompress) {
      return _externalBackends.cmixCompress(data);
    }
    return cmixCompress(data);
  }
  throw new Error(`Unsupported codec ID: ${cid}`);
}

async function decompressBackend(cid, payload, expectedLen) {
  if (cid === CODEC_STORE) return payload;
  if (cid === CODEC_ZLIB) return zlibDecompress(payload);
  if (cid === CODEC_CMIX) {
    if (_externalBackends?.cmixDecompress) {
      return _externalBackends.cmixDecompress(payload, expectedLen);
    }
    return cmixDecompress(payload, expectedLen);
  }
  throw new Error(
    `Unsupported codec ID ${cid} (use server boost for LZMA2/BZ2)`,
  );
}

export async function compressBytesBH01(
  data,
  mode = "balanced",
  filename = "data.bin",
  onProgress = null,
) {
  const tStart = performance.now();
  const digest = await sha256Bytes(data);
  const manifestRaw = new TextEncoder().encode(
    JSON.stringify({ name: filename }),
  );
  const manifestComp = await zlibCompress(manifestRaw);

  const plan = await deduplicateData(data);
  const encodedChunks = [];
  const raceLogs = [];
  const pipelines = {};

  for (let idx = 0; idx < plan.uniqueChunks.length; idx++) {
    const ch = plan.uniqueChunks[idx];
    const origLen = ch.length;
    const sample = ch.subarray(0, Math.min(origLen, 16384));
    const ent = shannonEntropy(sample);

    const deltaCand = bestDeltaCandidate(ch);
    const pred2Cand = pred2Forward(ch);
    const midoutCand = midoutForward(ch);
    let prankCand = null;
    if (
      ch.length >= 64 &&
      (mode === "balanced" || mode === "singularity" || mode === "predict") &&
      (ent <= 7.93 ||
        deltaCand !== null ||
        pred2Cand !== null ||
        midoutCand !== null)
    ) {
      prankCand = _externalBackends?.prankForward
        ? await _externalBackends.prankForward(ch)
        : prankForward(ch);
    }

    let best = {
      origLen,
      transformedLen: origLen,
      transformId: TRANSFORM_RAW,
      codecId: CODEC_STORE,
      payload: ch,
    };

    const candidates = new Map([[TRANSFORM_RAW, ch]]);
    if (
      ent <= 7.93 ||
      deltaCand !== null ||
      pred2Cand !== null ||
      midoutCand !== null
    ) {
      if (deltaCand !== null) candidates.set(TRANSFORM_DELTA, deltaCand);
      if (pred2Cand !== null) candidates.set(TRANSFORM_PRED2, pred2Cand);
      if (midoutCand !== null) candidates.set(TRANSFORM_MIDOUT, midoutCand);
      if (prankCand !== null) candidates.set(TRANSFORM_PRANK, prankCand);
      const colm = columnarForward(ch);
      if (colm !== null) candidates.set(TRANSFORM_COLUMNAR, colm);
      if (mode === "singularity" || mode === "cmix") {
        candidates.set(TRANSFORM_BWT, bwtMtfForward(ch));
      }
      if (mode === "balanced" || mode === "singularity") {
        if (
          ch.length >= 256 &&
          ((ch[0] === 0x7f && ch[1] === 0x45) ||
            (ch[0] === 0x4d && ch[1] === 0x5a))
        ) {
          candidates.set(TRANSFORM_BCJ, bcjForward(ch));
        }
      }
    }

    const pairs = [];
    if (
      ent > 7.93 &&
      deltaCand === null &&
      pred2Cand === null &&
      midoutCand === null
    ) {
      pairs.push([TRANSFORM_RAW, CODEC_ZLIB]);
    } else if (mode === "fast") {
      for (const tid of candidates.keys()) pairs.push([tid, CODEC_ZLIB]);
    } else if (mode === "cmix") {
      for (const tid of candidates.keys()) pairs.push([tid, CODEC_CMIX]);
    } else if (mode === "predict") {
      for (const tid of candidates.keys()) {
        if (
          tid === TRANSFORM_PRANK ||
          tid === TRANSFORM_PRED2 ||
          tid === TRANSFORM_MIDOUT ||
          tid === TRANSFORM_COLUMNAR ||
          tid === TRANSFORM_RAW
        ) {
          pairs.push([tid, CODEC_ZLIB]);
          if (candidates.get(tid).length <= 262144) {
            pairs.push([tid, CODEC_CMIX]);
          }
        }
      }
    } else {
      for (const tid of candidates.keys()) {
        pairs.push([tid, CODEC_ZLIB]);
        if (candidates.get(tid).length <= 262144) {
          pairs.push([tid, CODEC_CMIX]);
        }
      }
    }

    const chunkRace = [];
    for (const [tid, cid] of pairs) {
      const tBytes = candidates.get(tid);
      const t0 = performance.now();
      const comp = await compressBackend(cid, tBytes);
      const dt = performance.now() - t0;
      const label =
        tid === TRANSFORM_RAW
          ? CODEC_NAMES[cid]
          : `${TRANSFORM_NAMES[tid]}+${CODEC_NAMES[cid]}`;
      chunkRace.push({ pipeline: label, bytes: comp.length, ms: dt });
      if (comp.length < best.payload.length) {
        best = {
          origLen,
          transformedLen: tBytes.length,
          transformId: tid,
          codecId: cid,
          payload: comp,
        };
      }
    }

    const winLabel =
      best.transformId === TRANSFORM_RAW
        ? CODEC_NAMES[best.codecId]
        : `${TRANSFORM_NAMES[best.transformId]}+${CODEC_NAMES[best.codecId]}`;
    pipelines[winLabel] = (pipelines[winLabel] || 0) + 1;
    encodedChunks.push(best);
    raceLogs.push({
      chunkIndex: idx,
      origLen,
      compressedLen: best.payload.length,
      entropy: ent,
      winner: winLabel,
      candidates: chunkRace.sort((a, b) => a.bytes - b.bytes),
    });

    if (onProgress) {
      onProgress((idx + 1) / plan.uniqueChunks.length, winLabel);
    }
  }

  // Compute aggregate PRANK predictive accuracy if PRANK was evaluated
  let totalPredBytes = 0;
  let totalTop1 = 0;
  let totalTop3 = 0;
  for (const ch of plan.uniqueChunks) {
    if (ch.length >= 64) {
      const sample = ch.subarray(0, Math.min(ch.length, 32768));
      const pEnc = _externalBackends?.prankForward
        ? await _externalBackends.prankForward(sample)
        : prankForward(sample);
      const dv = new DataView(pEnc.buffer, pEnc.byteOffset, 12);
      totalPredBytes += dv.getUint32(0, true);
      totalTop1 += dv.getUint32(4, true);
      totalTop3 += dv.getUint32(8, true);
    }
  }

  const outParts = [
    MAGIC,
    new Uint8Array([0]),
    digest,
    encodeUvarint(data.length),
    encodeUvarint(manifestComp.length),
    manifestComp,
    encodeUvarint(encodedChunks.length),
  ];

  for (const ec of encodedChunks) {
    outParts.push(
      encodeUvarint(ec.origLen),
      encodeUvarint(ec.transformedLen),
      new Uint8Array([ec.transformId, ec.codecId]),
      encodeUvarint(ec.payload.length),
      ec.payload,
    );
  }
  outParts.push(encodeUvarint(plan.chunkIndices.length));
  for (const ref of plan.chunkIndices) outParts.push(encodeUvarint(ref));

  const archive = concatU8(outParts);
  const elapsedMs = performance.now() - tStart;
  const globalEntropy = shannonEntropy(
    data.subarray(0, Math.min(data.length, 65536)),
  );

  return {
    archive,
    stats: {
      originalBytes: data.length,
      compressedBytes: archive.length,
      ratio: archive.length > 0 ? data.length / archive.length : 1,
      savedPct:
        data.length > 0
          ? ((data.length - archive.length) / data.length) * 100
          : 0,
      entropy: globalEntropy,
      bpb: data.length > 0 ? (archive.length * 8) / data.length : 0,
      top1HitPct:
        totalPredBytes > 0 ? (totalTop1 / totalPredBytes) * 100 : null,
      top3HitPct:
        totalPredBytes > 0 ? (totalTop3 / totalPredBytes) * 100 : null,
      uniqueChunks: encodedChunks.length,
      totalChunks: plan.chunkIndices.length,
      dedupSavedBytes: plan.dedupSavedBytes,
      pipelines,
      sha256Hex: bytesToHex(digest),
      elapsedMs,
      throughputMBs:
        elapsedMs > 0 ? data.length / (1024 * 1024) / (elapsedMs / 1000) : 0,
      raceLogs,
    },
  };
}

export async function inspectBytesBH01(blob) {
  if (
    blob.length < 40 ||
    blob[0] !== 0x42 ||
    blob[1] !== 0x48 ||
    blob[2] !== 0x30 ||
    blob[3] !== 0x31
  ) {
    throw new Error("Invalid BH01 archive header");
  }
  const flags = blob[4];
  const isDir = Boolean(flags & FLAG_IS_DIR);
  const expectedDigest = blob.subarray(5, 37);
  let off = 37;
  let origLen, manifestLen;
  [origLen, off] = decodeUvarint(blob, off);
  [manifestLen, off] = decodeUvarint(blob, off);
  const manifestComp = blob.subarray(off, off + manifestLen);
  off += manifestLen;
  let manifestObj = { name: "data.bin" };
  try {
    if (manifestComp[0] === 0x7b) {
      manifestObj = JSON.parse(new TextDecoder().decode(manifestComp));
    } else if (manifestComp[0] === 0xfd) {
      manifestObj = { name: "archive-lzma-manifest" };
    } else {
      manifestObj = JSON.parse(
        new TextDecoder().decode(await zlibDecompress(manifestComp)),
      );
    }
  } catch {
    manifestObj = { name: "data.bin" };
  }

  let nUnique;
  [nUnique, off] = decodeUvarint(blob, off);
  const chunks = [];
  const pipelines = {};
  let uniqueRawBytes = 0;
  for (let i = 0; i < nUnique; i++) {
    let chOrig, chTrans, plen;
    [chOrig, off] = decodeUvarint(blob, off);
    [chTrans, off] = decodeUvarint(blob, off);
    const tid = blob[off];
    const cid = blob[off + 1];
    off += 2;
    [plen, off] = decodeUvarint(blob, off);
    const payload = blob.subarray(off, off + plen);
    off += plen;
    chunks.push({
      origLen: chOrig,
      transformedLen: chTrans,
      transformId: tid,
      codecId: cid,
      payload,
    });
    uniqueRawBytes += chOrig;
    const tName = TRANSFORM_NAMES[tid] || `T${tid}`;
    const cName =
      CODEC_NAMES[cid] || (cid === 3 ? "LZMA2" : cid === 2 ? "BZ2" : `C${cid}`);
    const label = tid === TRANSFORM_RAW ? cName : `${tName}+${cName}`;
    pipelines[label] = (pipelines[label] || 0) + 1;
  }

  let nRefs;
  [nRefs, off] = decodeUvarint(blob, off);
  const refs = [];
  for (let i = 0; i < nRefs; i++) {
    let r;
    [r, off] = decodeUvarint(blob, off);
    refs.push(r);
  }

  return {
    isDir,
    expectedDigest,
    sha256Hex: bytesToHex(expectedDigest),
    origLen,
    compressedBytes: blob.length,
    manifestObj,
    chunks,
    refs,
    pipelines,
    dedupSavedBytes: Math.max(0, origLen - uniqueRawBytes),
  };
}

export async function decompressBytesBH01(blob) {
  const parsed = await inspectBytesBH01(blob);
  if (parsed.isDir) {
    throw new Error(
      "Directory .bh archives require CLI or Server Boost extraction",
    );
  }
  const decodedUnique = [];
  for (const ch of parsed.chunks) {
    const trans = await decompressBackend(
      ch.codecId,
      ch.payload,
      ch.transformedLen,
    );
    decodedUnique.push(await invertTransform(ch.transformId, trans));
  }
  const out = new Uint8Array(parsed.origLen);
  let pos = 0;
  for (const idx of parsed.refs) {
    const u = decodedUnique[idx];
    out.set(u, pos);
    pos += u.length;
  }
  const actualDigest = await sha256Bytes(out);
  const actualHex = bytesToHex(actualDigest);
  if (actualHex !== parsed.sha256Hex) {
    throw new Error(`SHA-256 mismatch: ${actualHex} != ${parsed.sha256Hex}`);
  }
  return {
    data: out,
    filename: parsed.manifestObj.name || "restored.bin",
    sha256Hex: actualHex,
  };
}
