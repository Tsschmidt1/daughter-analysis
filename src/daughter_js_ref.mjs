// Independent zero-dependency Node.js (Float64) reference implementation of Daughter
// directly from model.safetensors + config.json, matching OpenAI's JS sampler equations.
import fs from 'node:fs';
import path from 'node:path';

function loadSafetensors(stPath) {
  const buf = fs.readFileSync(stPath);
  const headerLen = Number(buf.readBigUInt64LE(0));
  const header = JSON.parse(buf.subarray(8, 8 + headerLen).toString('utf8'));
  const dataStart = 8 + headerLen;
  const tensors = {};
  for (const [k, meta] of Object.entries(header)) {
    if (k === '__metadata__') continue;
    const [s, e] = meta.data_offsets;
    const slice = buf.subarray(dataStart + s, dataStart + e);
    const f32 = new Float32Array(slice.buffer, slice.byteOffset, slice.byteLength / 4);
    const f64 = new Float64Array(f32.length);
    for (let i = 0; i < f32.length; i++) f64[i] = f32[i];
    tensors[k] = { shape: meta.shape, data: f64 };
  }
  return tensors;
}

function matmulRowW(x, T, D_in, W, D_out) {
  // x: [T, D_in], W: [D_out, D_in] -> out: [T, D_out] = x @ W.T
  const out = new Float64Array(T * D_out);
  for (let t = 0; t < T; t++) {
    const xOff = t * D_in;
    const oOff = t * D_out;
    for (let o = 0; o < D_out; o++) {
      const wOff = o * D_in;
      let acc = 0.0;
      for (let i = 0; i < D_in; i++) acc += x[xOff + i] * W[wOff + i];
      out[oOff + o] = acc;
    }
  }
  return out;
}

function rmsNorm(x, T, D) {
  const out = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const off = t * D;
    let ss = 0.0;
    for (let i = 0; i < D; i++) {
      const v = x[off + i];
      ss += v * v;
    }
    const inv = 1.0 / Math.sqrt(ss / D + 1e-6);
    for (let i = 0; i < D; i++) out[off + i] = x[off + i] * inv;
  }
  return out;
}

function softmaxRow(arr, off, len) {
  let mx = -Infinity;
  for (let i = 0; i < len; i++) if (arr[off + i] > mx) mx = arr[off + i];
  let sum = 0.0;
  const out = new Float64Array(len);
  for (let i = 0; i < len; i++) {
    const v = Math.exp(arr[off + i] - mx);
    out[i] = v;
    sum += v;
  }
  for (let i = 0; i < len; i++) out[i] /= sum;
  return out;
}

class DaughterJS {
  constructor(folder) {
    const cfgRaw = JSON.parse(fs.readFileSync(path.join(folder, 'config.json'), 'utf8'));
    this.c = cfgRaw.config;
    this.vocab = cfgRaw.vocab;
    this.W = loadSafetensors(path.join(folder, 'model.safetensors'));
    const D = this.c.width;
    const V = this.c.vocab;
    const desc = this.W['descriptors'].data; // [128, 384]

    // embed [V, D] = (input.word + input.meaning @ descriptors).T
    this.embed = new Float64Array(V * D);
    this.unembed = new Float64Array(V * D);
    const iw = this.W['input.word'].data;
    const im = this.W['input.meaning'].data;
    const ow = this.W['output.word'].data;
    const om = this.W['output.meaning'].data;

    for (let d = 0; d < D; d++) {
      for (let v = 0; v < V; v++) {
        let sIn = iw[d * V + v];
        let sOut = ow[d * V + v];
        for (let r = 0; r < D; r++) {
          const dr = desc[r * V + v];
          sIn += im[d * D + r] * dr;
          sOut += om[d * D + r] * dr;
        }
        this.embed[v * D + d] = sIn;
        this.unembed[v * D + d] = sOut;
      }
    }
  }

  scores(x, T, name, posIdx) {
    const D = this.c.width;
    const half = D >> 1;
    const invSqrtD = 1.0 / Math.sqrt(D);
    const q = matmulRowW(x, T, D, this.W[name + '.q'].data, D);
    const kRaw = matmulRowW(x, T, D, this.W[name + '.k'].data, D);
    const k = new Float64Array(T * D);
    for (let t = 0; t < T; t++) {
      const dstOff = t * D;
      if (t > 0) {
        const prevOff = (t - 1) * D;
        for (let i = 0; i < half; i++) k[dstOff + i] = kRaw[prevOff + i];
      }
      for (let i = half; i < D; i++) k[dstOff + i] = kRaw[dstOff + i];
    }
    const pos = this.W[`position.${posIdx}`].data;
    const P = this.c.period;
    const s = new Float64Array(T * T);
    for (let i = 0; i < T; i++) {
      const qOff = i * D;
      for (let j = 0; j < T; j++) {
        if (j > i) {
          s[i * T + j] = -Infinity;
        } else {
          const kOff = j * D;
          let dot = 0.0;
          for (let d = 0; d < D; d++) dot += q[qOff + d] * k[kOff + d];
          s[i * T + j] = dot * invSqrtD + pos[i * P + j];
        }
      }
    }
    return s;
  }

  forwardLast(ids) {
    const T = ids.length;
    const D = this.c.width;
    const V = this.c.vocab;
    let x = new Float64Array(T * D);
    for (let t = 0; t < T; t++) {
      const id = ids[t];
      for (let d = 0; d < D; d++) x[t * D + d] = this.embed[id * D + d];
    }

    for (let l = 0; l < this.c.layers; l++) {
      const h = rmsNorm(x, T, D);
      const add = new Float64Array(T * D);
      for (let hi = 0; hi < this.c.heads; hi++) {
        const name = `layers.${l}.heads.${hi}`;
        const sc = this.scores(h, T, name, hi);
        const vMat = matmulRowW(h, T, D, this.W[name + '.v'].data, D);
        const ctx = new Float64Array(T * D);
        for (let i = 0; i < T; i++) {
          const a = softmaxRow(sc, i * T, T);
          for (let j = 0; j <= i; j++) {
            const w = a[j];
            for (let d = 0; d < D; d++) ctx[i * D + d] += w * vMat[j * D + d];
          }
        }
        const ho = matmulRowW(ctx, T, D, this.W[name + '.o'].data, D);
        for (let k = 0; k < T * D; k++) add[k] += ho[k];
      }
      for (let k = 0; k < T * D; k++) x[k] += add[k];

      const hMlp = rmsNorm(x, T, D);
      const act = matmulRowW(hMlp, T, D, this.W[`layers.${l}.first`].data, D);
      for (let k = 0; k < T * D; k++) if (act[k] < 0) act[k] = 0;
      const mo = matmulRowW(act, T, D, this.W[`layers.${l}.second`].data, D);
      for (let k = 0; k < T * D; k++) x[k] += mo[k];
    }

    const xNorm = rmsNorm(x, T, D);
    const ptrScores = this.scores(xNorm, T, 'pointer', this.c.heads);
    const lastT = T - 1;
    const bias = this.W['bias'].data;
    const both = new Float64Array(V + T);
    for (let v = 0; v < V; v++) {
      let dot = 0.0;
      for (let d = 0; d < D; d++) dot += xNorm[lastT * D + d] * this.unembed[v * D + d];
      both[v] = dot + bias[lastT * V + v];
    }
    for (let j = 0; j < T; j++) both[V + j] = ptrScores[lastT * T + j];
    const probsBoth = softmaxRow(both, 0, V + T);
    const pTotal = new Float64Array(V);
    for (let v = 0; v < V; v++) pTotal[v] = probsBoth[v];
    let copyMass = 0.0;
    for (let j = 0; j < T; j++) {
      const cp = probsBoth[V + j];
      pTotal[ids[j]] += cp;
      copyMass += cp;
    }
    const logProbs = new Array(V);
    for (let v = 0; v < V; v++) logProbs[v] = Math.log(pTotal[v]);
    return { logProbs, copyMass };
  }

  greedyGenerate(seedIds, steps) {
    const seq = seedIds.slice();
    for (let s = 0; s < steps; s++) {
      const { logProbs } = this.forwardLast(seq);
      logProbs[1] = -Infinity; // mask <unk> identically to daughter.py
      let bestId = 0;
      let bestVal = -Infinity;
      for (let v = 0; v < logProbs.length; v++) {
        if (logProbs[v] > bestVal) {
          bestVal = logProbs[v];
          bestId = v;
        }
      }
      seq.push(bestId);
    }
    return seq;
  }
}

// CLI:
//   node daughter_js_ref.mjs <seed_dir> <prompts.json> <out.json>
//   node daughter_js_ref.mjs <seed_dir> <prompts.json> <out.json> --greedy <steps>
const [seedDir, promptsFile, outFile, modeFlag, stepsArg] = process.argv.slice(2);
const model = new DaughterJS(seedDir);
const prompts = JSON.parse(fs.readFileSync(promptsFile, 'utf8'));
if (modeFlag === '--greedy') {
  const steps = parseInt(stepsArg || '46', 10);
  const trajectories = prompts.map((ids) => model.greedyGenerate(ids, steps));
  fs.writeFileSync(outFile, JSON.stringify(trajectories));
} else {
  const results = prompts.map((ids) => model.forwardLast(ids));
  fs.writeFileSync(outFile, JSON.stringify(results));
}
