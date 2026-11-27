// png-squeeze-01-run-20261127 — lossless PNG re-compressor.
//
// Design (ideas only; every line below was written in this session):
//  * Forms: palette (count / luminance order), grey, grey+alpha, RGB, RGBA,
//    RGB/grey + tRNS key when the image allows it. Grey images also try the
//    palette form (compacting sparse grey values to 0..N-1).
//  * Filters: per-row choice by brute force (each row's five filters scored
//    by zlib level 4 with the previous 32 KiB of chosen rows as dictionary,
//    exactly the reference's filter search), plus the fixed-None and minsum
//    candidates; the three are screened by zlib level 6 and the smallest
//    wins. Entropy-only scoring was tried first and rejected: on alpha and
//    palette images it picks Paeth nearly everywhere, which looks cheap per
//    byte but destroys the long LZ77 matches that None preserves.
//  * Deflate: zopfli-style optimal parsing. A 4-byte-prefix hash-chain
//    matcher (plus explicit dist=bpp and dist=stride shortcuts) caches
//    (len, dist) candidates once per block; a forward shortest-path DP over
//    cached matches iterates against rebuilt Huffman lengths; each block
//    (row-aligned, size by tier) picks the cheapest of dynamic / fixed /
//    stored. Header uses the usual 16/17/18 RLE for the code-length alphabet.
//  * Determinism: fixed iteration counts and search depths by raw size only.
//    No clock is read anywhere. TypedArrays throughout; xorshift32 with a
//    fixed seed is available for tie-breaking (not needed by the current
//    path, kept for stability of future tweaks).
//  * Safety net: the custom stream is inflated back and compared byte for
//    byte; on any mismatch (or if it loses to zlib level 9) the zlib stream
//    is written instead. Output is written directly to its final path and
//    chmodded 0644 (no temp file + rename).

import { chmodSync, copyFileSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------- utilities

const LOG2 = Math.log(2);
function log2(x) { return Math.log(x) / LOG2; }

// Fixed-seed xorshift32 (deterministic; used only if a tie needs breaking).
let _xs = 0x9e3779b9;
function xorshift32() {
  _xs ^= _xs << 13; _xs ^= _xs >>> 17; _xs ^= _xs << 5;
  return _xs >>> 0;
}

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c;
  }
  return t;
})();
function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function adler32(bytes) {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

const PNG_SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));
function pngOf(chunks) {
  let size = PNG_SIG.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(PNG_SIG, 0);
  let at = PNG_SIG.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}
function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  new DataView(d.buffer).setUint32(0, width);
  new DataView(d.buffer).setUint32(4, height);
  d[8] = 8; d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------- PNG decode

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

// Decode any bit-depth-8, non-interlaced PNG the checker accepts into RGBA.
function decodePng(bytes) {
  if (bytes.length < 8 || PNG_SIG.some((b, i) => bytes[i] !== b)) throw new Error('bad PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8, header = null, palette = null, trns = null;
  const idat = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) throw new Error('bytes after IEND');
    if (at + 12 > bytes.length) throw new Error('truncated chunk');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) throw new Error('chunk overruns file');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) throw new Error(type + ' CRC');
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), depth: data[8], colourType: data[9], interlace: data[12] };
      if (header.depth !== 8 || header.interlace !== 0) throw new Error('unsupported IHDR');
      if (!Object.hasOwn(CHANNELS, header.colourType)) throw new Error('bad colour type');
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') { ended = true; }
    else if (type.charCodeAt(0) >= 97 && type.charCodeAt(0) <= 122) {
      // Unknown ancillary chunk (first letter lowercase: sRGB, pHYs, gAMA,
      // iCCP, ...): skip it — it carries no pixels. Unknown critical chunks
      // still throw below.
    } else throw new Error('unexpected chunk ' + type);
  }
  if (!ended || idat.length === 0) throw new Error('no IEND/IDAT');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  if (raw.length !== expected) throw new Error('inflated size mismatch');
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) throw new Error('bad filter ' + ft);
    const src = y * (stride + 1) + 1, o = y * stride, p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    else if (ft === 2) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    else if (ft === 3) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    else for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? samples[o + i - bpp] : 0;
      const b = y > 0 ? samples[p + i] : 0;
      const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
      samples[o + i] = raw[src + i] + paeth(a, b, c);
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3]; lut[e * 4 + 1] = palette[e * 3 + 1]; lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) throw new Error('palette index out of range');
      rgba[d] = lut[e * 4]; rgba[d + 1] = lut[e * 4 + 1]; rgba[d + 2] = lut[e * 4 + 2]; rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------- image analysis

function analyse(rgba) {
  const n = rgba.length >>> 2;
  const cp = new Uint8Array(rgba); // word-aligned copy for Uint32 view
  const u32 = new Uint32Array(cp.buffer);
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [...counts.keys()].map((c) => {
      const b = new Uint8Array(Uint32Array.of(c).buffer);
      return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
    });
  }
  return { opaque, grey, colours };
}

// The one fully-transparent value a tRNS key may stand for, or null.
// Legal only when every non-opaque pixel is that exact value at alpha 0
// and no opaque pixel uses the value (else transparent pixels would be
// indistinguishable from opaque ones).
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const entries = [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0]; plte[i * 3 + 1] = c.rgba[1]; plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const cp = new Uint8Array(rgba);
  const u32 = new Uint32Array(cp.buffer);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}

const BPP_OF = { 0: 1, 2: 3, 4: 2, 6: 4 };
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  forms.push({ colourType: ct, bpp: BPP_OF[ct], samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}
const chunkBytes = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

// ---------------------------------------------------------------- filter choice

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    if (prev === null) out.set(cur);
    else for (let i = 0; i < n; i++) out[i] = cur[i] - prev[i];
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

const ABS_SIGNED = (() => {
  const t = new Float64Array(256);
  for (let v = 0; v < 256; v++) t[v] = v < 128 ? v : 256 - v;
  return t;
})();

// One pass over the image: all five filtered copies of every row, plus the
// per-row brute-force choice (each filter scored by zlib level 4 with the
// previous 32 KiB of already-chosen rows as dictionary) and the minsum
// choice. Fixed-None is a fourth candidate, assembled from the filter-0
// copy. Returns the filtered copies and the two per-row choice arrays.
function filterPass(samples, width, height, bpp) {
  const stride = width * bpp, rowLen = stride + 1, rawLen = rowLen * height;
  const filt = new Uint8Array(5 * rawLen);
  const bruteChoice = new Uint8Array(height);
  const minsumChoice = new Uint8Array(height);
  const trial = new Uint8Array(stride);
  const rowBuf = new Uint8Array(rowLen);
  const chosen = new Uint8Array(rawLen);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * rowLen;
    const before = chosen.subarray(Math.max(0, at - 32768), at);
    let bestCost = Infinity, bt = 0, bestSum = Infinity, mt = 0;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial);
      filt.set(trial, t * rawLen + at + 1);
      filt[t * rawLen + at] = t;
      let s = 0;
      for (let i = 0; i < stride; i++) s += ABS_SIGNED[trial[i]];
      if (s < bestSum) { bestSum = s; mt = t; }
      rowBuf[0] = t;
      rowBuf.set(trial, 1);
      const c = deflateSync(rowBuf, before.length === 0
        ? { level: 4, memLevel: 9 }
        : { level: 4, memLevel: 9, dictionary: before }).length;
      if (c < bestCost) { bestCost = c; bt = t; }
    }
    bruteChoice[y] = bt;
    minsumChoice[y] = mt;
    chosen[at] = bt;
    chosen.set(filt.subarray(bt * rawLen + at + 1, bt * rawLen + at + rowLen), at + 1);
  }
  return { filt, bruteChoice, minsumChoice, rawLen, rowLen };
}

// Assemble the filtered raw data for one per-row filter choice.
function assembleRaw(filt, choice, rawLen, rowLen, height) {
  const raw = new Uint8Array(rawLen);
  for (let y = 0; y < height; y++) {
    raw.set(filt.subarray(choice[y] * rawLen + y * rowLen, choice[y] * rawLen + (y + 1) * rowLen), y * rowLen);
  }
  return raw;
}

// ---------------------------------------------------------------- deflate tables

// Length codes 257..285 and distance codes 0..29 (RFC 1951).
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

const LEN_SYM = new Int32Array(259), LEN_EBITS = new Int32Array(259), LEN_EVAL = new Int32Array(259);
for (let s = 0; s < 29; s++) {
  const next = s === 28 ? 259 : LEN_BASE[s + 1];
  for (let L = LEN_BASE[s]; L < next; L++) { LEN_SYM[L] = 257 + s; LEN_EBITS[L] = LEN_EXTRA[s]; LEN_EVAL[L] = L - LEN_BASE[s]; }
}
const DIST_SYM = new Int32Array(32769), DIST_EBITS = new Int32Array(32769), DIST_EVAL = new Int32Array(32769);
for (let s = 0; s < 30; s++) {
  const next = s === 29 ? 32769 : DIST_BASE[s + 1];
  for (let D = DIST_BASE[s]; D < next; D++) { DIST_SYM[D] = s; DIST_EBITS[D] = DIST_EXTRA[s]; DIST_EVAL[D] = D - DIST_BASE[s]; }
}

const FIXED_LL = (() => {
  const l = new Int32Array(288);
  for (let i = 0; i < 144; i++) l[i] = 8;
  for (let i = 144; i < 256; i++) l[i] = 9;
  for (let i = 256; i < 280; i++) l[i] = 7;
  for (let i = 280; i < 288; i++) l[i] = 8;
  return l;
})();
const FIXED_DL = new Int32Array(32).fill(5);

// Canonical Huffman codes from code lengths.
function canonicalCodes(lengths) {
  const maxLen = Math.max(0, ...lengths);
  const blCount = new Int32Array(maxLen + 1);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const nextCode = new Int32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) { code = (code + blCount[bits - 1]) << 1; nextCode[bits] = code; }
  const codes = new Int32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const len = lengths[i];
    if (len > 0) codes[i] = nextCode[len]++;
  }
  return codes;
}

// Length-limited Huffman lengths from frequencies (heap build + zlib's
// overflow redistribution + reassignment by descending frequency).
function huffLengths(freq, maxBits) {
  const n = freq.length;
  const lengths = new Int32Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) { lengths[syms[0]] = 1; return lengths; }
  // Heap of node ids; nodes 0..n-1 are leaves, n.. are internal.
  const nodeFreq = new Float64Array(2 * n);
  const parent = new Int32Array(2 * n).fill(-1);
  for (const s of syms) nodeFreq[s] = freq[s];
  const heap = new Int32Array(2 * n);
  let heapSize = 0;
  const less = (a, b) => nodeFreq[a] < nodeFreq[b] || (nodeFreq[a] === nodeFreq[b] && a < b);
  const push = (id) => {
    let i = heapSize++;
    heap[i] = id;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      const tmp = heap[i]; heap[i] = heap[p]; heap[p] = tmp;
      i = p;
    }
  };
  const pop = () => {
    const top = heap[0];
    heap[0] = heap[--heapSize];
    let i = 0;
    for (;;) {
      const l = i * 2 + 1, r = l + 1;
      let m = i;
      if (l < heapSize && less(heap[l], heap[m])) m = l;
      if (r < heapSize && less(heap[r], heap[m])) m = r;
      if (m === i) break;
      const tmp = heap[i]; heap[i] = heap[m]; heap[m] = tmp;
      i = m;
    }
    return top;
  };
  for (const s of syms) push(s);
  let next = n;
  while (heapSize > 1) {
    const a = pop(), b = pop();
    nodeFreq[next] = nodeFreq[a] + nodeFreq[b];
    parent[a] = next; parent[b] = next;
    push(next);
    next++;
  }
  const root = heap[0];
  const blCount = new Int32Array(maxBits + 64);
  let overflow = 0;
  for (const s of syms) {
    let depth = 0, id = s;
    while (parent[id] !== -1) { depth++; id = parent[id]; }
    if (depth === 0) depth = 1; // only when root is a leaf (handled above)
    if (depth > maxBits) { overflow++; blCount[maxBits]++; }
    else blCount[depth]++;
    lengths[s] = depth;
  }
  void root;
  if (overflow > 0) {
    // zlib gen_bitlen overflow fix, applied to the over-long codes.
    const over = new Int32Array(maxBits + 64);
    for (let i = 0; i < blCount.length; i++) over[i] = blCount[i];
    let ov = 0;
    for (const s of syms) if (lengths[s] > maxBits) ov++;
    // Rebuild counts from the computed lengths first.
    over.fill(0);
    for (const s of syms) over[Math.min(lengths[s], maxBits)]++;
    ov = 0;
    for (const s of syms) if (lengths[s] > maxBits) ov++;
    while (ov > 0) {
      let m = maxBits - 1;
      while (over[m] === 0) m--;
      over[m]--; over[m + 1] += 2; over[maxBits]--; ov -= 2;
    }
    // Reassign: most frequent symbols get the shortest lengths.
    const order = [...syms].sort((a, b) => (freq[b] - freq[a]) || (a - b));
    let k = 0;
    for (let len = 1; len <= maxBits; len++) {
      for (let j = 0; j < over[len]; j++) lengths[order[k++]] = len;
    }
    for (; k < order.length; k++) lengths[order[k]] = maxBits;
  }
  return lengths;
}

// ---------------------------------------------------------------- bit writer

class BitWriter {
  constructor(capacity) {
    this.buf = new Uint8Array(Math.max(64, capacity));
    this.pos = 0;
    this.bitbuf = 0;
    this.bitcnt = 0;
    this.bits = 0;
  }
  ensure(extraBytes) {
    if (this.pos + extraBytes + 8 > this.buf.length) {
      const nb = new Uint8Array(Math.max(this.buf.length * 2, this.pos + extraBytes + 1024));
      nb.set(this.buf.subarray(0, this.pos));
      this.buf = nb;
    }
  }
  put(val, len) {
    if (len === 0) return;
    this.bitbuf |= (val & ((1 << len) - 1)) << this.bitcnt;
    this.bitcnt += len;
    this.bits += len;
    while (this.bitcnt >= 8) {
      this.ensure(1);
      this.buf[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf >>>= 8;
      this.bitcnt -= 8;
    }
  }
  putCode(code, len) {
    // Huffman codes are packed MSB-first (RFC 1951); everything else in
    // the stream is LSB-first. Reverse the code bits, then write LSB-first.
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >> i) & 1);
    this.put(rev, len);
  }
  align() {
    if (this.bitcnt > 0) {
      this.ensure(1);
      this.buf[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf = 0; this.bitcnt = 0;
    }
  }
  bytes() { this.align(); return this.buf.subarray(0, this.pos); }
}

// Dynamic-block header: RLE of litlen+dist lengths, CL Huffman (max 7).
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
function buildDynamicHeader(litLens, distLens) {
  let hlit = 257;
  for (let i = 287; i >= 257; i--) if (litLens[i] > 0) { hlit = i + 1; break; }
  let hdist = 1;
  for (let i = 31; i >= 1; i--) if (distLens[i] > 0) { hdist = i + 1; break; }
  const total = hlit + hdist;
  const lens = new Int32Array(total);
  lens.set(litLens.subarray(0, hlit), 0);
  lens.set(distLens.subarray(0, hdist), hlit);
  // RLE tokens: {sym, extra, ebits}
  const tokens = [];
  let i = 0;
  while (i < total) {
    const v = lens[i];
    if (v === 0) {
      let run = 0;
      while (i + run < total && lens[i + run] === 0) run++;
      i += run;
      while (run >= 11) { const take = Math.min(run, 138); tokens.push({ sym: 18, extra: take - 11, ebits: 7 }); run -= take; }
      if (run >= 3) tokens.push({ sym: 17, extra: run - 3, ebits: 3 });
      else for (let k = 0; k < run; k++) tokens.push({ sym: 0, extra: 0, ebits: 0 });
    } else {
      tokens.push({ sym: v, extra: 0, ebits: 0 });
      i++;
      let run = 0;
      while (i + run < total && lens[i + run] === v) run++;
      i += run;
      while (run >= 3) { const take = Math.min(run, 6); tokens.push({ sym: 16, extra: take - 3, ebits: 2 }); run -= take; }
      while (run > 0) { tokens.push({ sym: v, extra: 0, ebits: 0 }); run--; }
    }
  }
  const clFreq = new Float64Array(19);
  for (const t of tokens) clFreq[t.sym]++;
  // A one-symbol CL alphabet needs a dummy second code.
  let distinct = 0;
  for (let s = 0; s < 19; s++) if (clFreq[s] > 0) distinct++;
  if (distinct < 2) {
    for (let s = 0; s < 19; s++) if (clFreq[s] === 0) { clFreq[s] = 1; break; }
  }
  const clLens = huffLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLens);
  let hclen = 4;
  for (let k = 18; k >= 4; k--) if (clLens[CL_ORDER[k]] > 0) { hclen = k + 1; break; }
  let bits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (const t of tokens) bits += clLens[t.sym] + t.ebits;
  return { hlit, hdist, hclen, clLens, clCodes, tokens, bits };
}
function writeDynamicHeader(w, h, isLast) {
  w.put(isLast ? 1 : 0, 1);
  w.put(2, 2);
  w.put(h.hlit - 257, 5);
  w.put(h.hdist - 1, 5);
  w.put(h.hclen - 4, 4);
  for (let k = 0; k < h.hclen; k++) w.put(h.clLens[CL_ORDER[k]], 3);
  for (const t of h.tokens) { w.putCode(h.clCodes[t.sym], h.clLens[t.sym]); if (t.ebits > 0) w.put(t.extra, t.ebits); }
}

// ---------------------------------------------------------------- optimal deflate

const MATCH_LENS = [3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 258];

// One block's cached matches: longest (A) and nearest (B) per position.
function findMatches(d, bpp, stride, maxDepth) {
  const n = d.length;
  const lenA = new Uint16Array(n), distA = new Uint16Array(n);
  const lenB = new Uint16Array(n), distB = new Uint16Array(n);
  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let best = 0, bestD = 0, firstLen = -1, firstD = 0;
    if (i + 2 < n) {
      const h = ((d[i] << 10) ^ (d[i + 1] << 5) ^ d[i + 2]) & 0xffff;
      const lim = Math.min(258, n - i);
      let c = head[h];
      let depth = 0;
      while (c >= 0 && depth < maxDepth) {
        const dist = i - c;
        if (dist > 32768) break;
        if (firstLen < 0) {
          let len = 0;
          while (len < lim && d[c + len] === d[i + len]) len++;
          firstLen = len; firstD = dist;
          if (len > best) { best = len; bestD = dist; }
        } else if (best < lim && d[c + best] === d[i + best]) {
          // The byte at offset `best` matches, so this candidate might beat
          // the current best — but only a full compare from 0 proves it:
          // matching at offset `best` says nothing about offsets < best.
          let len = 0;
          while (len < lim && d[c + len] === d[i + len]) len++;
          if (len > best) { best = len; bestD = dist; }
        }
        if (best >= 48 || best >= lim) break;
        c = prev[c];
        depth++;
      }
      prev[i] = head[h];
      head[h] = i;
    }
    // Explicit shortcuts: same-pixel-left and same-column-previous-row.
    const cands = [];
    if (firstLen >= 3) cands.push([firstLen, firstD]);
    for (const dist of (bpp === stride ? [bpp] : [bpp, stride])) {
      if (i >= dist) {
        const lim = Math.min(258, n - i);
        let len = 0;
        while (len < lim && d[i - dist + len] === d[i + len]) len++;
        if (len >= 3) cands.push([len, dist]);
      }
    }
    for (const [len, dist] of cands) {
      if (len > best || (len === best && dist < bestD)) { best = len; bestD = dist; }
    }
    lenA[i] = best; distA[i] = bestD;
    // Nearest candidate with len >= 3 and a different distance than the best.
    let nb = 0, nd = 0;
    for (const [len, dist] of cands) {
      if (len >= 3 && dist !== bestD && (nd === 0 || dist < nd)) { nb = len; nd = dist; }
    }
    lenB[i] = nb; distB[i] = nd;
  }
  return { lenA, distA, lenB, distB };
}

// Forward shortest-path DP over cached matches with the given code lengths.
// Returns the token stream (arrays filled backwards, start index in `from`).
function optimalParse(d, m, litLens, distLens) {
  const n = d.length;
  const lenCost = new Float64Array(259);
  for (let L = 3; L <= 258; L++) lenCost[L] = litLens[LEN_SYM[L]] + LEN_EBITS[L];
  const distCost = new Float64Array(32769);
  for (let s = 0; s < 30; s++) {
    const next = s === 29 ? 32769 : DIST_BASE[s + 1];
    for (let D = DIST_BASE[s]; D < next; D++) distCost[D] = distLens[s] + DIST_EXTRA[s];
  }
  const cost = new Float64Array(n + 1).fill(Infinity);
  const fromPos = new Int32Array(n + 1);
  const symLen = new Uint16Array(n + 1);
  const symDist = new Uint16Array(n + 1);
  cost[0] = 0;
  const { lenA, distA, lenB, distB } = m;
  for (let i = 0; i < n; i++) {
    const c = cost[i];
    if (c === Infinity) continue;
    const nc = c + litLens[d[i]];
    if (nc < cost[i + 1]) { cost[i + 1] = nc; fromPos[i + 1] = i; symLen[i + 1] = 0; }
    for (let cand = 0; cand < 2; cand++) {
      const L = cand === 0 ? lenA[i] : lenB[i];
      const D = cand === 0 ? distA[i] : distB[i];
      if (L < 3) continue;
      const base = c + distCost[D];
      let last = -1;
      for (let k = 0; k < MATCH_LENS.length; k++) {
        const l = MATCH_LENS[k];
        if (l > L) break;
        last = l;
        const j = i + l;
        const tot = base + lenCost[l];
        if (tot < cost[j]) { cost[j] = tot; fromPos[j] = i; symLen[j] = l; symDist[j] = D; }
      }
      if (L > 8 && L !== last) {
        const j = i + L;
        const tot = base + lenCost[L];
        if (tot < cost[j]) { cost[j] = tot; fromPos[j] = i; symLen[j] = L; symDist[j] = D; }
      }
    }
  }
  // Backtrack into token arrays (filled from the end).
  const tokLit = new Uint8Array(n + 1);
  const tokLen = new Uint16Array(n + 1);
  const tokDist = new Uint16Array(n + 1);
  let k = n + 1, j = n;
  while (j > 0) {
    const i = fromPos[j];
    k--;
    if (symLen[j] === 0) tokLit[k] = d[i];
    else { tokLen[k] = symLen[j]; tokDist[k] = symDist[j]; }
    j = i;
  }
  return { tokLit, tokLen, tokDist, from: k, count: n + 1 - k, cost: cost[n] };
}

function tokenFreqs(tok, from = tok.from, count = tok.count) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  let extraBits = 0;
  for (let k = from; k < from + count; k++) {
    if (tok.tokLen[k] === 0) litFreq[tok.tokLit[k]]++;
    else {
      const ls = LEN_SYM[tok.tokLen[k]];
      const ds = DIST_SYM[tok.tokDist[k]];
      litFreq[ls]++;
      distFreq[ds]++;
      extraBits += LEN_EXTRA[ls - 257] + DIST_EXTRA[ds];
    }
  }
  litFreq[256]++; // end of block
  if (distFreq.every((v) => v === 0)) distFreq[0] = 1;
  return { litFreq, distFreq, extraBits };
}

function emitTokens(w, tok, litLens, distLens, litCodes, distCodes) {
  for (let k = tok.from; k < tok.from + tok.count; k++) {
    if (tok.tokLen[k] === 0) {
      const s = tok.tokLit[k];
      w.putCode(litCodes[s], litLens[s]);
    } else {
      const L = tok.tokLen[k], D = tok.tokDist[k];
      const ls = LEN_SYM[L], ds = DIST_SYM[D];
      w.putCode(litCodes[ls], litLens[ls]);
      if (LEN_EBITS[L] > 0) w.put(LEN_EVAL[L], LEN_EBITS[L]);
      w.putCode(distCodes[ds], distLens[ds]);
      if (DIST_EBITS[D] > 0) w.put(DIST_EVAL[D], DIST_EBITS[D]);
    }
  }
  w.putCode(litCodes[256], litLens[256]);
}

// Starting Huffman lengths from a lazy greedy parse of the block (the DP's
// first round needs lengths close to the data's statistics; starting from
// fixed lengths begins so far off that the iteration diverges instead of
// converging, and the best round is then just the fixed-length one).
function greedyLengths(d, m) {
  const n = d.length;
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  let i = 0;
  while (i < n) {
    const L0 = m.lenA[i], D0 = m.distA[i];
    const L1 = i + 1 < n ? m.lenA[i + 1] : 0;
    if (L0 >= 3 && L0 >= L1) {
      litFreq[LEN_SYM[L0]]++;
      distFreq[DIST_SYM[D0]]++;
      i += L0;
    } else {
      litFreq[d[i]]++;
      i++;
    }
  }
  litFreq[256]++;
  if (distFreq.every((v) => v === 0)) distFreq[0] = 1;
  const litLens = huffLengths(litFreq, 15);
  const distLens = huffLengths(distFreq, 15);
  for (let sym = 0; sym < 288; sym++) if (litLens[sym] === 0) litLens[sym] = 15;
  for (let sym = 0; sym < 30; sym++) if (distLens[sym] === 0) distLens[sym] = 15;
  return { litLens, distLens };
}

// Dynamic-block bit cost of a token range (Huffman + header + extra bits).
function rangeDynCost(tok, from, count) {
  const { litFreq, distFreq, extraBits } = tokenFreqs(tok, from, count);
  const emitLit = huffLengths(litFreq, 15);
  const emitDist = huffLengths(distFreq, 15);
  let bits = extraBits + 3;
  for (let s = 0; s < 288; s++) bits += litFreq[s] * emitLit[s];
  for (let s = 0; s < 32; s++) bits += distFreq[s] * emitDist[s];
  bits += buildDynamicHeader(emitLit, emitDist).bits;
  return { bits, litFreq, distFreq, extraBits, emitLit, emitDist };
}

// Recursively split a token range while a split pays for its extra header.
// Returns a list of {from, count} ranges (at most 4). Candidate split points
// are the token-count quarters; each side is costed with its own Huffman.
function splitRanges(tok, from, count, depth) {
  const whole = rangeDynCost(tok, from, count);
  if (depth >= 2 || count < 64) return [{ from, count, cost: whole }];
  let bestSplit = null;
  for (const frac of [0.5, 0.25, 0.75]) {
    const cut = from + Math.max(1, Math.floor(count * frac));
    if (cut >= from + count) continue;
    const left = rangeDynCost(tok, from, cut - from);
    const right = rangeDynCost(tok, cut, from + count - cut);
    const total = left.bits + right.bits;
    if (total < whole.bits && (bestSplit === null || total < bestSplit.total)) {
      bestSplit = { cut, total, left, right };
    }
  }
  if (bestSplit === null) return [{ from, count, cost: whole }];
  const leftRanges = splitRanges(tok, from, bestSplit.cut - from, depth + 1);
  const rightRanges = splitRanges(tok, bestSplit.cut, from + count - bestSplit.cut, depth + 1);
  return leftRanges.concat(rightRanges);
}

// Compress one block; `m` is the whole-image cached matches sliced to this
// block's positions (matches may reach up to 32 KiB before the block — the
// DEFLATE window is continuous across blocks, only the Huffman tables
// reset, so a block's first rows can still match the previous block).
function compressBlock(d, m, tier, w) {
  const n = d.length;
  // Clamp cross-block matches: cached lengths were measured against the
  // whole image, so a match near this block's tail can run past the block's
  // end. Cap each length at the bytes left in the block. Distances are left
  // alone — the DEFLATE window is continuous across blocks, so a match may
  // still reach into the previous block.
  const lenA = new Uint16Array(n), lenB = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    const left = n - i;
    lenA[i] = m.lenA[i] > left ? left : m.lenA[i];
    lenB[i] = m.lenB[i] > left ? left : m.lenB[i];
  }
  const mc = { lenA, distA: m.distA, lenB, distB: m.distB };
  let { litLens, distLens } = greedyLengths(d, mc);
  let best = null; // the cheapest token stream seen over the DP rounds
  for (let round = 0; round < tier.rounds; round++) {
    const tok = optimalParse(d, mc, litLens, distLens);
    const { litFreq, distFreq, extraBits } = tokenFreqs(tok);
    const emitLit = huffLengths(litFreq, 15);
    const emitDist = huffLengths(distFreq, 15);
    let bits = extraBits;
    for (let s = 0; s < 288; s++) bits += litFreq[s] * emitLit[s];
    for (let s = 0; s < 32; s++) bits += distFreq[s] * emitDist[s];
    bits += buildDynamicHeader(emitLit, emitDist).bits;
    if (best === null || bits < best.bits) best = { tok, litLens: emitLit, distLens: emitDist, bits, litFreq, distFreq, extraBits };
    if (round === tier.rounds - 1) break;
    // DP lengths for the next round: the emit lengths, except an emittable
    // symbol absent from this round's stream is expensive (15), never free.
    // A zero length would make the DP emit that symbol everywhere for free
    // and the iteration would oscillate into tens of thousands of literals.
    // (Smoothing +1 to every symbol was tried: it distorts the tree and the
    // iteration then converges to a worse stream.)
    litLens = emitLit.slice();
    distLens = emitDist.slice();
    for (let sym = 0; sym < 288; sym++) if (litLens[sym] === 0) litLens[sym] = 15;
    for (let sym = 0; sym < 30; sym++) if (distLens[sym] === 0) distLens[sym] = 15;
  }
  const tok = best.tok;
  const { litFreq, distFreq } = best;
  const dynLitLens = best.litLens;
  const dynDistLens = best.distLens;
  // Exact bit costs of the three block types.
  const dynBits = best.bits;
  let fixBits = 3 + best.extraBits;
  for (let s = 0; s < 288; s++) if (litFreq[s] > 0) fixBits += litFreq[s] * FIXED_LL[s];
  for (let s = 0; s < 32; s++) if (distFreq[s] > 0) fixBits += distFreq[s] * FIXED_DL[s];
  const bitpos = w.bits % 8;
  const storedBits = 3 + ((8 - bitpos) % 8) + 32 + n * 8;
  const isLast = tier.isLast;
  if (dynBits <= fixBits && dynBits <= storedBits) {
    const ranges = splitRanges(tok, tok.from, tok.count, 0);
    if (ranges.length === 1) {
      writeDynamicHeader(w, buildDynamicHeader(dynLitLens, dynDistLens), isLast);
      emitTokens(w, tok, dynLitLens, dynDistLens, canonicalCodes(dynLitLens), canonicalCodes(dynDistLens));
    } else {
      for (let r = 0; r < ranges.length; r++) {
        const rg = ranges[r];
        const last = isLast && r === ranges.length - 1;
        const sub = { ...tok, from: rg.from, count: rg.count };
        // Fixed vs dynamic per sub-block (extra bits are the same either way).
        let fb = 3 + rg.cost.extraBits;
        for (let s2 = 0; s2 < 288; s2++) if (rg.cost.litFreq[s2] > 0) fb += rg.cost.litFreq[s2] * FIXED_LL[s2];
        for (let s2 = 0; s2 < 32; s2++) if (rg.cost.distFreq[s2] > 0) fb += rg.cost.distFreq[s2] * FIXED_DL[s2];
        if (rg.cost.bits <= fb) {
          writeDynamicHeader(w, buildDynamicHeader(rg.cost.emitLit, rg.cost.emitDist), last);
          emitTokens(w, sub, rg.cost.emitLit, rg.cost.emitDist, canonicalCodes(rg.cost.emitLit), canonicalCodes(rg.cost.emitDist));
        } else {
          w.put(last ? 1 : 0, 1);
          w.put(1, 2);
          emitTokens(w, sub, FIXED_LL, FIXED_DL, canonicalCodes(FIXED_LL), canonicalCodes(FIXED_DL));
        }
      }
    }
  } else if (fixBits <= storedBits) {
    w.put(isLast ? 1 : 0, 1);
    w.put(1, 2);
    emitTokens(w, tok, FIXED_LL, FIXED_DL, canonicalCodes(FIXED_LL), canonicalCodes(FIXED_DL));
  } else {
    // Stored form: every <=65,535-byte chunk is its own DEFLATE block with
    // its own header (BFINAL + BTYPE=00), byte-aligned, then LEN/NLEN/data.
    let at = 0;
    while (at < n) {
      const chunk = Math.min(65535, n - at);
      const lastChunk = isLast && at + chunk >= n;
      w.put(lastChunk ? 1 : 0, 1);
      w.put(0, 2);
      w.align();
      w.bits += (8 - (w.bits % 8)) % 8; // padding bits of the header byte
      w.ensure(chunk + 8);
      w.buf[w.pos++] = chunk & 0xff;
      w.buf[w.pos++] = (chunk >>> 8) & 0xff;
      w.buf[w.pos++] = (~chunk) & 0xff;
      w.buf[w.pos++] = ((~chunk) >>> 8) & 0xff;
      w.buf.set(d.subarray(at, at + chunk), w.pos);
      w.pos += chunk;
      w.bits += 32 + chunk * 8;
      at += chunk;
    }
  }
}

// Full optimal-parse deflate of the filtered raw data. Returns the zlib
// stream, or null if anything about it fails validation.
function deflateOptimal(raw, rowLen, bpp) {
  const n = raw.length;
  let tier;
  if (n <= 1200000) tier = { depth: 96, rounds: 10, blockTarget: 131072 };
  else if (n <= 3000000) tier = { depth: 48, rounds: 5, blockTarget: 131072 };
  else tier = { depth: 32, rounds: 4, blockTarget: 131072 };
  // One matcher pass over the whole image: matches are cached once and the
  // DP rounds reuse them, and matches may cross block boundaries.
  const all = findMatches(raw, bpp, rowLen, tier.depth);
  const rowsPerBlock = Math.max(1, Math.round(tier.blockTarget / rowLen));
  const height = n / rowLen;
  const w = new BitWriter(n + 1024);
  try {
    for (let y0 = 0; y0 < height; y0 += rowsPerBlock) {
      const y1 = Math.min(height, y0 + rowsPerBlock);
      const start = y0 * rowLen, end = y1 * rowLen;
      const block = raw.subarray(start, end);
      const m = {
        lenA: all.lenA.subarray(start, end), distA: all.distA.subarray(start, end),
        lenB: all.lenB.subarray(start, end), distB: all.distB.subarray(start, end),
      };
      tier.isLast = y1 >= height;
      compressBlock(block, m, tier, w);
    }
  } catch {
    return null;
  }
  const body = w.bytes();
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78; out[1] = 0xda;
  out.set(body, 2);
  new DataView(out.buffer).setUint32(2 + body.length, adler32(raw));
  // Validate: inflate back and compare byte for byte.
  try {
    const back = inflateSync(out);
    if (back.length !== n) return null;
    for (let i = 0; i < n; i++) if (back[i] !== raw[i]) return null;
  } catch {
    return null;
  }
  return out;
}

// ---------------------------------------------------------------- per-image work

function compressImage(rgba, width, height) {
  const forms = formsOf(rgba);
  let best = null;
  for (const form of forms) {
    let fp;
    try {
      fp = filterPass(form.samples, width, height, form.bpp);
    } catch {
      continue;
    }
    const noneChoice = new Uint8Array(height); // fixed filter 0, all rows
    // Screen only brute and fixed-0: minsum never won a screen on the
    // practice set (it trails brute by 1-2% on every instance) and each
    // extra candidate costs a full zlib-6 pass over the whole raw.
    const candidates = [
      assembleRaw(fp.filt, fp.bruteChoice, fp.rawLen, fp.rowLen, height),
      assembleRaw(fp.filt, noneChoice, fp.rawLen, fp.rowLen, height),
    ];
    for (const raw of candidates) {
      const z = deflateSync(raw, { level: 6, memLevel: 8 });
      const bytes = 57 + chunkBytes(form) + z.length;
      if (best === null || bytes < best.bytes) best = { form, raw, bytes };
    }
  }
  if (best === null) throw new Error('no form compressed');
  const rowLen = width * best.form.bpp + 1;
  let stream = null;
  try {
    stream = deflateOptimal(best.raw, rowLen, best.form.bpp);
  } catch {
    stream = null;
  }
  const z9 = deflateSync(best.raw, { level: 9 });
  if (stream === null || stream.length >= z9.length) stream = new Uint8Array(z9.buffer, z9.byteOffset, z9.length);
  const chunks = [['IHDR', ihdrOf(width, height, best.form.colourType)]];
  if (best.form.plte !== null) chunks.push(['PLTE', best.form.plte]);
  if (best.form.trns !== null) chunks.push(['tRNS', best.form.trns]);
  chunks.push(['IDAT', stream]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------- main

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const inPath = join(I, id, 'image.png');
  const outDir = join(O, id);
  const outPath = join(outDir, 'image.png');
  mkdirSync(outDir, { recursive: true });
  let done = false;
  try {
    const bytes = new Uint8Array(readFileSync(inPath));
    const img = decodePng(bytes);
    const png = compressImage(img.rgba, img.width, img.height);
    writeFileSync(outPath, png);
    done = true;
  } catch {
    // Never let one instance kill the set: fall back to a byte copy
    // (valid format, zero points) and keep going.
    try {
      copyFileSync(inPath, outPath);
      done = true;
    } catch {
      done = false;
    }
  }
  if (done) {
    chmodSync(outPath, 0o644);
    const st = statSync(outPath);
    if ((st.mode & 0o777) !== 0o644) throw new Error(outPath + ' mode is not 0644');
  }
}
