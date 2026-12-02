import {
  compressBytesBH01,
  decompressBytesBH01,
  inspectBytesBH01,
} from "./engine.js";

self.onmessage = async (event) => {
  const { id, action, payload } = event.data;
  try {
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
