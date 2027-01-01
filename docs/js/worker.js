/**
 * RawMatch Browser Web Worker
 * Loads @colorhythm/libraw-wasm (833 KB single-threaded WASM, no SharedArrayBuffer required),
 * decodes 16-bit camera RAWs, caches decoded RAW for instant parameter re-application,
 * and runs BGU + Clamped Fast Guided Highlight Clarity + Auto-Sharpness completely locally.
 */

import {
  alignRawToPreview,
  applyExifOrientationRgb,
  computeMetrics,
  extractNormalizedExifApp1,
  fitAndApplyBgu,
  fitAndApplyLut3d,
  float32RgbToRgba8,
  injectExifApp1IntoJpeg,
  matchCdf,
  pickBestPreviewCandidate,
  refineClarityAndSharpness,
  resizeRgbF32,
} from "./engine.js";

const LIBRAW_ESM_URL = "https://cdn.jsdelivr.net/npm/@colorhythm/libraw-wasm@1.1.1/+esm";
const LIBRAW_WASM_URL = "https://cdn.jsdelivr.net/npm/@colorhythm/libraw-wasm@1.1.1/dist/libraw.wasm";

let LibRawClass = null;
let wasmInitPromise = null;

// Cache last decoded single-photo RAW so re-applying sliders takes ~1s without re-running LibRaw
let cachedSession = null;

async function ensureLibRaw() {
  if (wasmInitPromise) return wasmInitPromise;
  wasmInitPromise = (async () => {
    const mod = await import(LIBRAW_ESM_URL);
    LibRawClass = mod.LibRaw;
    await LibRawClass.initialize(fetch(LIBRAW_WASM_URL));
    return LibRawClass;
  })();
  return wasmInitPromise;
}

async function decodeJpegBlobToFloat32Rgb(jpegBytes, orientation = 1) {
  const blob = new Blob([jpegBytes], { type: "image/jpeg" });
  // Ask createImageBitmap not to auto-rotate so our EXIF orientation handling is consistent across browsers
  const bitmap = await createImageBitmap(blob, { imageOrientation: "none" });
  const w = bitmap.width;
  const h = bitmap.height;
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();

  const rgba = ctx.getImageData(0, 0, w, h).data;
  const rgb = new Float32Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i] / 255;
    rgb[j + 1] = rgba[i + 1] / 255;
    rgb[j + 2] = rgba[i + 2] / 255;
  }
  return applyExifOrientationRgb(rgb, w, h, orientation);
}

async function encodeFloat32RgbToBlob(rgbF32, w, h, format = "jpg", quality = 95, exifApp1 = null) {
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d");
  const rgba = float32RgbToRgba8(rgbF32, w, h);
  ctx.putImageData(new ImageData(rgba, w, h), 0, 0);

  const mime = format === "png" ? "image/png" : "image/jpeg";
  const blob = await canvas.convertToBlob({
    type: mime,
    quality: format === "jpg" ? Math.max(0.5, Math.min(1.0, quality / 100)) : undefined,
  });

  if (format === "jpg" && exifApp1) {
    const rawBuf = new Uint8Array(await blob.arrayBuffer());
    const withExif = injectExifApp1IntoJpeg(rawBuf, exifApp1);
    return new Blob([withExif], { type: "image/jpeg" });
  }
  return blob;
}

async function decodeRawBuffer(fileName, arrayBuffer, onStatus) {
  onStatus("Loading LibRaw WebAssembly (833 KB, cached after first load)...");
  const LibRaw = await ensureLibRaw();

  onStatus(`Decoding 16-bit RAW (${fileName})...`);
  const rawBytes = new Uint8Array(arrayBuffer);
  const lr = new LibRaw();
  await lr.waitUntilReady();

  let librawThumbBytes = null;
  let imgWidth = 0;
  let imgHeight = 0;
  let rawRgbF32 = null;
  let make = "";
  let model = "";

  try {
    lr.open(arrayBuffer);
    lr.setUseCameraWb(1);
    lr.setNoAutoBright(1);
    lr.setOutputBps(16);
    lr.setOutputColor(1); // sRGB
    lr.setHighlight(2);   // Blend
    lr.setDemosaic(4);    // DCB

    lr.unpack();
    try {
      lr.unpackThumb();
      const thumb = lr.dcrawMakeMemThumb();
      if (thumb && thumb.type_ === "LIBRAW_IMAGE_JPEG" && thumb.data && thumb.data.length > 10000) {
        librawThumbBytes = new Uint8Array(thumb.data);
      }
    } catch {
      // Fallback TIFF/structural extractor handles it
    }

    const ip = lr.getIParams();
    make = (ip?.make || "").trim();
    model = (ip?.model || "").trim();

    lr.dcrawProcess();
    const img = lr.dcrawMakeMemImage();
    imgWidth = img.width;
    imgHeight = img.height;

    const u16 = new Uint16Array(img.data.buffer, img.data.byteOffset, img.data.byteLength / 2);
    rawRgbF32 = new Float32Array(u16.length);
    const inv65535 = 1 / 65535;
    for (let i = 0; i < u16.length; i++) rawRgbF32[i] = u16[i] * inv65535;
  } finally {
    try {
      lr.recycle();
    } catch {
      // ignore cleanup error
    }
  }

  onStatus("Extracting embedded preview & EXIF...");
  const { best, meta } = pickBestPreviewCandidate(rawBytes, librawThumbBytes);
  if (!best) {
    throw new Error("No embedded JPEG preview found inside this RAW file.");
  }

  const prevDecoded = await decodeJpegBlobToFloat32Rgb(best.bytes, best.orientation);
  const exifApp1 = extractNormalizedExifApp1(best.bytes);

  return {
    fileName,
    make: make || meta.make || "",
    model: model || meta.model || "",
    rawRgbF32,
    rawW: imgWidth,
    rawH: imgHeight,
    prevRgbF32: prevDecoded.data,
    prevW: prevDecoded.width,
    prevH: prevDecoded.height,
    previewSource: best.source,
    exifApp1,
  };
}

async function runColorMatchPipeline(decoded, opts, onStatus) {
  const t0 = performance.now();
  const {
    method = "bgu",
    strength = 1.0,
    clarity = 0.9,
    sharpness = 0.75,
    outputFormat = "jpg",
    jpgQuality = 95,
    autoAlign = true,
    preserveExif = true,
    returnPreviewBlobs = true,
  } = opts;

  let rawAligned, rw, rh, transformName, shiftPx;
  if (autoAlign) {
    onStatus("Auto-aligning orientation & mirror...");
    const al = alignRawToPreview(
      decoded.rawRgbF32,
      decoded.rawW,
      decoded.rawH,
      decoded.prevRgbF32,
      decoded.prevW,
      decoded.prevH,
      true
    );
    rawAligned = al.data;
    rw = al.width;
    rh = al.height;
    transformName = al.transformName;
    shiftPx = al.shiftPx;
  } else {
    rawAligned = decoded.rawRgbF32;
    rw = decoded.rawW;
    rh = decoded.rawH;
    transformName = "identity";
    shiftPx = [0, 0];
  }

  let methodUsed = method;
  let warning = null;
  const shiftMag = Math.hypot(shiftPx[0], shiftPx[1]);
  if (method === "bgu" && shiftMag > 6.0) {
    methodUsed = "lut3d";
    warning = `Detected ${shiftMag.toFixed(1)}px geometric shift (likely in-camera lens warp); auto-switched to global 3D LUT.`;
  }

  onStatus(`Fitting ${methodUsed.toUpperCase()} color & local HDR...`);
  let matched;
  if (methodUsed === "bgu") {
    matched = fitAndApplyBgu(rawAligned, rw, rh, decoded.prevRgbF32, decoded.prevW, decoded.prevH);
  } else if (methodUsed === "lut3d") {
    matched = fitAndApplyLut3d(rawAligned, rw, rh, decoded.prevRgbF32, decoded.prevW, decoded.prevH);
  } else {
    matched = matchCdf(rawAligned, rw, rh, decoded.prevRgbF32, decoded.prevW, decoded.prevH);
  }

  // Blend strength
  let blended = matched;
  if (strength < 0.999) {
    blended = new Float32Array(matched.length);
    const inv = 1 - strength;
    for (let i = 0; i < matched.length; i++) {
      blended[i] = Math.max(0, Math.min(1, matched[i] * strength + rawAligned[i] * inv));
    }
  }

  onStatus("Refining highlights, clarity & RAW micro-texture...");
  const effClarity = shiftMag > 6.0 ? 0 : clarity * strength;
  const finalRgb = refineClarityAndSharpness(
    blended,
    rw,
    rh,
    decoded.prevRgbF32,
    decoded.prevW,
    decoded.prevH,
    effClarity,
    sharpness
  );

  const metrics = computeMetrics(finalRgb, rw, rh, decoded.prevRgbF32, decoded.prevW, decoded.prevH);
  const exifToWrite = preserveExif && outputFormat === "jpg" ? decoded.exifApp1 : null;

  onStatus("Encoding full-resolution output...");
  const exportBlob = await encodeFloat32RgbToBlob(finalRgb, rw, rh, outputFormat, jpgQuality, exifToWrite);
  const exportBuf = await exportBlob.arrayBuffer();

  let rawWebBuf = null;
  let prevWebBuf = null;
  if (returnPreviewBlobs) {
    const rawBlob = await encodeFloat32RgbToBlob(rawAligned, rw, rh, "jpg", 90, null);
    rawWebBuf = await rawBlob.arrayBuffer();
    const prevUp = resizeRgbF32(decoded.prevRgbF32, decoded.prevW, decoded.prevH, rw, rh);
    const prevBlob = await encodeFloat32RgbToBlob(prevUp, rw, rh, "jpg", 90, null);
    prevWebBuf = await prevBlob.arrayBuffer();
  }

  const elapsedS = (performance.now() - t0) / 1000;
  return {
    meta: {
      fileName: decoded.fileName,
      make: decoded.make,
      model: decoded.model,
      previewSize: [decoded.prevW, decoded.prevH],
      outputSize: [rw, rh],
      previewSource: decoded.previewSource,
      transformName,
      methodUsed,
      psnrDb: metrics.psnrDb,
      deltaE: metrics.deltaE,
      exifPreserved: Boolean(exifToWrite),
      elapsedS,
      warning,
      outputFormat,
    },
    exportBuf,
    rawWebBuf,
    prevWebBuf,
  };
}

self.onmessage = async (e) => {
  const { id, type, payload } = e.data;
  const sendStatus = (text) => self.postMessage({ id, type: "status", text });

  try {
    if (type === "process_single") {
      const tTotal0 = performance.now();
      const decoded = await decodeRawBuffer(payload.fileName, payload.buffer, sendStatus);
      cachedSession = decoded;
      const out = await runColorMatchPipeline(decoded, payload.options, sendStatus);
      out.meta.elapsedS = (performance.now() - tTotal0) / 1000;
      const transfers = [out.exportBuf];
      if (out.rawWebBuf) transfers.push(out.rawWebBuf);
      if (out.prevWebBuf) transfers.push(out.prevWebBuf);
      self.postMessage({ id, type: "done", result: out }, transfers);
    } else if (type === "reprocess_cached") {
      if (!cachedSession) throw new Error("No RAW image loaded in worker.");
      const out = await runColorMatchPipeline(cachedSession, payload.options, sendStatus);
      const transfers = [out.exportBuf];
      if (out.rawWebBuf) transfers.push(out.rawWebBuf);
      if (out.prevWebBuf) transfers.push(out.prevWebBuf);
      self.postMessage({ id, type: "done", result: out }, transfers);
    } else if (type === "process_batch_item") {
      const tTotal0 = performance.now();
      const decoded = await decodeRawBuffer(payload.fileName, payload.buffer, sendStatus);
      const out = await runColorMatchPipeline(
        decoded,
        { ...payload.options, returnPreviewBlobs: false },
        sendStatus
      );
      out.meta.elapsedS = (performance.now() - tTotal0) / 1000;
      self.postMessage({ id, type: "done", result: out }, [out.exportBuf]);
    }
  } catch (err) {
    self.postMessage({ id, type: "error", message: err?.message || String(err) });
  }
};
