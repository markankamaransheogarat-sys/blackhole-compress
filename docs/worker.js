import {
  compressBytesBH01,
  decompressBytesBH01,
  inspectBytesBH01,
  setExternalBackends,
} from "./engine.js";

let bridgeSeq = 0;
const bridgePending = new Map();

function callNativeBridge(method, bytes, extra = null) {
  return new Promise((resolve, reject) => {
    const rpcId = ++bridgeSeq;
    bridgePending.set(rpcId, { resolve, reject });
    const copy = bytes.slice();
    self.postMessage(
      { type: "bridge", rpcId, method, data: copy.buffer, extra },
      [copy.buffer],
    );
  });
}

function configureNativeBridge(enabled) {
  if (!enabled) {
    setExternalBackends(null);
    return;
  }
  setExternalBackends({
    cmixCompress: (u8) => callNativeBridge("cmixCompress", u8),
    cmixDecompress: (u8, outLen) =>
      callNativeBridge("cmixDecompress", u8, outLen),
    zlibCompress: (u8) => callNativeBridge("zlibCompress", u8),
    zlibDecompress: (u8) => callNativeBridge("zlibDecompress", u8),
    prankForward: (u8) => callNativeBridge("prankForward", u8),
    prankInverse: (u8) => callNativeBridge("prankInverse", u8),
  });
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (msg.type === "bridge_reply") {
    const p = bridgePending.get(msg.rpcId);
    if (!p) return;
    bridgePending.delete(msg.rpcId);
    if (msg.error) p.reject(new Error(msg.error));
    else p.resolve(new Uint8Array(msg.data));
    return;
  }

  const { id, action, payload } = msg;
  try {
    configureNativeBridge(Boolean(payload?.useAndroidNative));
    if (action === "compress") {
      const { data, mode, filename } = payload;
      const result = await compressBytesBH01(
        new Uint8Array(data),
        mode,
        filename,
        (progress, stage) => {
          self.postMessage({ id, type: "progress", progress, stage });
        },
      );
      self.postMessage(
        {
          id,
          type: "done",
          result: {
            archive: result.archive.buffer.slice(
              result.archive.byteOffset,
              result.archive.byteOffset + result.archive.byteLength,
            ),
            stats: result.stats,
          },
        },
        [result.archive.buffer],
      );
    } else if (action === "decompress") {
      const { archive } = payload;
      const res = await decompressBytesBH01(new Uint8Array(archive));
      self.postMessage(
        {
          id,
          type: "done",
          result: {
            data: res.data.buffer,
            filename: res.filename,
            sha256Hex: res.sha256Hex,
          },
        },
        [res.data.buffer],
      );
    } else if (action === "inspect") {
      const { archive } = payload;
      const info = await inspectBytesBH01(new Uint8Array(archive));
      self.postMessage({
        id,
        type: "done",
        result: {
          isDir: info.isDir,
          sha256Hex: info.sha256Hex,
          origLen: info.origLen,
          compressedBytes: info.compressedBytes,
          filename: info.manifestObj?.name || "data.bin",
          uniqueChunks: info.chunks.length,
          totalChunks: info.refs.length,
          dedupSavedBytes: info.dedupSavedBytes,
          pipelines: info.pipelines,
        },
      });
    }
  } catch (err) {
    self.postMessage({
      id,
      type: "error",
      error: err?.message || String(err),
    });
  }
};
