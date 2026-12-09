import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  PLANT_SPECIES_CLASSES,
  type DatasetManifestRecord,
  type LightingGroup,
  type PathologyClass,
  type PlantSpeciesClass,
} from '../types';
import { extractBotanicalFeaturesFromBuffer } from '../ml/preprocessing';

const DATASET_SCHEMA_VERSION = 'v4-15species-5groups';

function encodePng(width: number, height: number, rgba: Uint8Array): Buffer {
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    const rowStart = y * (width * 4 + 1);
    raw[rowStart] = 0;
    const srcStart = y * width * 4;
    for (let i = 0; i < width * 4; i++) {
      raw[rowStart + 1 + i] = rgba[srcStart + i];
    }
  }

  const compressed = zlib.deflateSync(raw);

  function crc32(buf: Buffer): number {
    let crc = 0xffffffff;
    for (let i = 0; i < buf.length; i++) {
      crc ^= buf[i];
      for (let j = 0; j < 8; j++) {
        crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
      }
    }
    return (crc ^ 0xffffffff) >>> 0;
  }

  function makeChunk(type: string, data: Buffer): Buffer {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length, 0);
    const typeBuf = Buffer.from(type, 'ascii');
    const crcBuf = Buffer.alloc(4);
    const combined = Buffer.concat([typeBuf, data]);
    crcBuf.writeUInt32BE(crc32(combined), 0);
    return Buffer.concat([len, typeBuf, data, crcBuf]);
  }

  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  return Buffer.concat([
    signature,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', compressed),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
}

function seededRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function inEllipse(px: number, py: number, cx: number, cy: number, rx: number, ry: number, rot = 0): boolean {
  const cos = Math.cos(rot);
  const sin = Math.sin(rot);
  const dx = px - cx;
  const dy = py - cy;
  const tx = dx * cos + dy * sin;
  const ty = -dx * sin + dy * cos;
  return (tx * tx) / (rx * rx) + (ty * ty) / (ry * ry) <= 1;
}

function inSerratedLeaflet(
  px: number,
  py: number,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  rot: number,
  toothAmp = 1.6,
  toothFreq = 0.65
): { inside: boolean; isVein: boolean } {
  const cos = Math.cos(rot);
  const sin = Math.sin(rot);
  const dx = px - cx;
  const dy = py - cy;
  const tx = dx * cos + dy * sin;
  const ty = -dx * sin + dy * cos;
  const normY = ty / ry;
  if (Math.abs(normY) > 1) return { inside: false, isVein: false };
  // Pointed oval profile with fine marginal teeth
  const halfW = rx * Math.pow(Math.max(0, 1 - normY * normY), 0.72) * (1 + 0.12 * normY);
  const tooth = toothAmp * Math.abs(Math.sin(ty * toothFreq));
  const inside = Math.abs(tx) <= Math.max(0, halfW + tooth * (1 - Math.abs(normY) * 0.6));
  const isVein =
    Math.abs(tx) < 0.95 ||
    (inside && Math.abs((ty - Math.abs(tx) * 0.65) % 6.5) < 0.75);
  return { inside, isVein };
}

/**
 * Evaluates species-authentic botanical leaf geometry & venation for all 15 Indian plants.
 */
function sampleSpeciesGeometry(
  species: PlantSpeciesClass,
  rx: number,
  ry: number
): { insideLeaf: boolean; onStem: boolean; isVein: boolean; baseRgb: [number, number, number] } {
  let insideLeaf = false;
  let onStem = false;
  let isVein = false;
  let baseRgb: [number, number, number] = [46, 128, 44];

  switch (species) {
    case 'Mango': {
      // Long narrow lanceolate blade, curved tip, herringbone parallel lateral veins
      const normY = ry / 52;
      const halfW = Math.abs(normY) <= 1 ? 16 * Math.pow(Math.max(0, 1 - normY * normY), 0.7) * (1 - 0.1 * normY) : 0;
      insideLeaf = Math.abs(normY) <= 1 && Math.abs(rx) <= halfW;
      onStem = ry >= 48 && ry <= 60 && Math.abs(rx) < 1.8;
      isVein = Math.abs(rx) < 1.3 || Math.abs((ry - Math.abs(rx) * 0.7) % 9.5) < 0.9;
      baseRgb = [42, 124, 38];
      break;
    }
    case 'Guava': {
      // Broad oblong-elliptic leaf with deeply impressed parallel arcuate veins, matte olive-green
      const normY = ry / 44;
      const halfW = Math.abs(normY) <= 1 ? 26 * Math.sqrt(Math.max(0, 1 - normY * normY * 0.85)) : 0;
      insideLeaf = Math.abs(normY) <= 1 && Math.abs(rx) <= halfW;
      onStem = ry >= 42 && ry <= 54 && Math.abs(rx) < 2.2;
      isVein = Math.abs(rx) < 1.8 || Math.abs((ry - Math.abs(rx) * 0.45) % 8.5) < 1.25;
      baseRgb = [68, 134, 52];
      break;
    }
    case 'Hibiscus': {
      // Broad ovate coarsely serrated leaf with prominent palmate/pinnate venation
      const normY = ry / 44;
      const serration = 2.8 * Math.abs(Math.sin(ry * 0.52));
      const baseW = Math.abs(normY) <= 1 ? 30 * Math.pow(Math.max(0, 1 - normY * normY), 0.68) * (1 + 0.25 * normY) : 0;
      insideLeaf = Math.abs(normY) <= 1 && Math.abs(rx) <= Math.max(0, baseW + serration);
      onStem = ry >= 41 && ry <= 58 && Math.abs(rx) < 2.1;
      isVein =
        Math.abs(rx) < 1.5 ||
        Math.abs((ry - 14) + Math.abs(rx) * 0.72) < 1.2 ||
        Math.abs((ry - Math.abs(rx) * 0.78) % 11) < 1.1;
      baseRgb = [44, 124, 38];
      break;
    }
    case 'Rose': {
      // Pinnate compound leaf: 5 serrated pointed-oval leaflets along central rachis
      onStem = Math.abs(rx) < 1.6 && ry >= -40 && ry <= 56;
      const term = inSerratedLeaflet(rx, ry, 0, -28, 15, 22, 0, 1.5, 0.75);
      const uL = inSerratedLeaflet(rx, ry, -22, -4, 11, 16, -1.15, 1.3, 0.8);
      const uR = inSerratedLeaflet(rx, ry, 22, -4, 11, 16, 1.15, 1.3, 0.8);
      const lL = inSerratedLeaflet(rx, ry, -19, 22, 9.5, 14, -1.1, 1.1, 0.85);
      const lR = inSerratedLeaflet(rx, ry, 19, 22, 9.5, 14, 1.1, 1.1, 0.85);
      insideLeaf = term.inside || uL.inside || uR.inside || lL.inside || lR.inside;
      isVein = term.isVein || uL.isVein || uR.isVein || lL.isVein || lR.isVein || Math.abs(rx) < 1.1;
      baseRgb = [36, 98, 42];
      break;
    }
    case 'Almond': {
      // Narrow elliptic-acuminate blade, finely crenate edge, pale sage green
      const normY = ry / 48;
      const halfW = Math.abs(normY) <= 1 ? 17 * Math.sqrt(Math.max(0, 1 - normY * normY)) * (1 - 0.12 * normY) : 0;
      insideLeaf = Math.abs(normY) <= 1 && Math.abs(rx) <= halfW + 0.8 * Math.sin(ry * 0.8);
      onStem = ry >= 46 && ry <= 58 && Math.abs(rx) < 1.6;
      isVein = Math.abs(rx) < 1.2 || Math.abs((ry - Math.abs(rx) * 0.75) % 11) < 0.8;
      baseRgb = [62, 138, 60];
      break;
    }
    case 'Pomegranate': {
      // Opposite cluster of small narrow glossy oblong leaves along twig
      onStem = Math.abs(rx) < 1.5 && ry >= -46 && ry <= 54;
      const l1 = inEllipse(rx, ry, -16, -22, 12, 6, -0.5);
      const r1 = inEllipse(rx, ry, 16, -22, 12, 6, 0.5);
      const l2 = inEllipse(rx, ry, -18, 2, 13, 6.5, -0.45);
      const r2 = inEllipse(rx, ry, 18, 2, 13, 6.5, 0.45);
      const l3 = inEllipse(rx, ry, -15, 26, 11, 5.5, -0.4);
      const r3 = inEllipse(rx, ry, 15, 26, 11, 5.5, 0.4);
      insideLeaf = l1 || r1 || l2 || r2 || l3 || r3;
      isVein = Math.abs(rx) < 1.2;
      baseRgb = [36, 126, 44];
      break;
    }
    case 'Jackfruit': {
      // Thick leathery obovate blade (broadest near upper third), dark emerald with bright midrib
      const normY = ry / 48;
      const halfW = Math.abs(normY) <= 1 ? 28 * Math.sqrt(Math.max(0, 1 - normY * normY)) * (1 - 0.28 * normY) : 0;
      insideLeaf = Math.abs(normY) <= 1 && Math.abs(rx) <= halfW;
      onStem = ry >= 45 && ry <= 58 && Math.abs(rx) < 2.6;
      isVein = Math.abs(rx) < 2.1 || Math.abs((ry - Math.abs(rx) * 0.55) % 14) < 1.2;
      baseRgb = [28, 96, 36];
      break;
    }
    case 'Neem': {
      // Imparipinnate compound frond with curved sickle-shaped serrated leaflets
      onStem = Math.abs(rx) < 1.4 && ry >= -46 && ry <= 56;
      const tip = inEllipse(rx, ry, 0, -38, 7, 13, 0.15);
      let pairs = false;
      for (const yOff of [-22, -6, 10, 26]) {
        const left = inEllipse(rx, ry, -18, yOff + Math.sin(rx * 0.12) * 3, 14, 5.2, -0.35);
        const right = inEllipse(rx, ry, 18, yOff - Math.sin(rx * 0.12) * 3, 14, 5.2, 0.35);
        if (left || right) pairs = true;
      }
      insideLeaf = tip || pairs;
      isVein = Math.abs(rx) < 1.0;
      baseRgb = [56, 142, 46];
      break;
    }
    case 'Jasmine': {
      // Paired opposite glossy broad-ovate leaves with acuminate tips
      onStem = Math.abs(rx) < 1.6 && ry >= -36 && ry <= 56;
      const top = inEllipse(rx, ry, 0, -26, 14, 18, 0);
      const l = inEllipse(rx, ry, -20, 10, 16, 12, -0.5);
      const r = inEllipse(rx, ry, 20, 10, 16, 12, 0.5);
      insideLeaf = top || l || r;
      isVein = Math.abs(rx) < 1.3 || Math.abs((ry - 10) - Math.abs(rx) * 0.4) < 1.0;
      baseRgb = [42, 132, 48];
      break;
    }
    case 'Indian Gooseberry (Amla)': {
      // Feathery pinnate branchlet with dense rows of small linear-oblong leaflets
      onStem = Math.abs(rx) < 1.3 && ry >= -48 && ry <= 56;
      for (let yOff = -42; yOff <= 38; yOff += 8.5) {
        if (inEllipse(rx, ry, -12, yOff, 10, 2.7, -0.15) || inEllipse(rx, ry, 12, yOff, 10, 2.7, 0.15)) {
          insideLeaf = true;
          break;
        }
      }
      isVein = Math.abs(rx) < 1.1;
      baseRgb = [74, 152, 58];
      break;
    }
    case 'Tomato': {
      // Deeply lobed pinnatisect compound tomato leaf with toothed terminal & lateral lobes
      onStem = Math.abs(rx) < 1.9 && ry >= -30 && ry <= 56;
      const term = inSerratedLeaflet(rx, ry, 0, -24, 18, 28, 0, 3.2, 0.36);
      const latL = inSerratedLeaflet(rx, ry, -25, 10, 13, 22, -1.05, 2.8, 0.4);
      const latR = inSerratedLeaflet(rx, ry, 25, 10, 13, 22, 1.05, 2.8, 0.4);
      const subL = inEllipse(rx, ry, -10, 24, 7, 4.5, -0.4);
      const subR = inEllipse(rx, ry, 10, 24, 7, 4.5, 0.4);
      insideLeaf = term.inside || latL.inside || latR.inside || subL || subR;
      isVein = term.isVein || latL.isVein || latR.isVein || Math.abs(rx) < 1.4;
      baseRgb = [68, 136, 48];
      break;
    }
    case 'Chilli': {
      // Pointed ovate-lanceolate herbaceous bright green leaf
      const normY = ry / 44;
      const halfW = Math.abs(normY) <= 1 ? 20 * Math.pow(Math.max(0, 1 - normY * normY), 0.75) * (1 + 0.18 * normY) : 0;
      insideLeaf = Math.abs(normY) <= 1 && Math.abs(rx) <= halfW;
      onStem = ry >= 42 && ry <= 56 && Math.abs(rx) < 1.8;
      isVein = Math.abs(rx) < 1.4 || Math.abs((ry - Math.abs(rx) * 0.65) % 13) < 0.9;
      baseRgb = [58, 148, 46];
      break;
    }
    case 'Brinjal': {
      // Broad sinuate-lobed velvety dull green leaf
      const normY = ry / 46;
      const lobes = 4.2 * Math.sin(ry * 0.22);
      const baseW = Math.abs(normY) <= 1 ? 31 * Math.sqrt(Math.max(0, 1 - normY * normY)) : 0;
      insideLeaf = Math.abs(normY) <= 1 && Math.abs(rx) <= Math.max(0, baseW + lobes);
      onStem = ry >= 44 && ry <= 58 && Math.abs(rx) < 2.6;
      isVein = Math.abs(rx) < 2.0 || Math.abs((ry - Math.abs(rx) * 0.55) % 15) < 1.3;
      baseRgb = [66, 118, 54];
      break;
    }
    case 'Banana': {
      // Broad rectangular-paddle lamina with dense perpendicular parallel veins
      const normY = ry / 50;
      const halfW = Math.abs(normY) <= 1 ? 33 * Math.pow(Math.max(0, 1 - normY * normY), 0.35) : 0;
      insideLeaf = Math.abs(normY) <= 1 && Math.abs(rx) <= halfW;
      onStem = ry >= 47 && ry <= 60 && Math.abs(rx) < 3.4;
      isVein = Math.abs(rx) < 2.6 || Math.abs(ry % 5.5) < 0.85;
      baseRgb = [42, 138, 48];
      break;
    }
    case 'Curry Leaves': {
      // Pinnate aromatic frond with 9–11 small asymmetric glossy dark-green leaflets
      onStem = Math.abs(rx) < 1.4 && ry >= -46 && ry <= 56;
      const tip = inEllipse(rx, ry, 0, -40, 6.5, 9, 0);
      let pairs = false;
      for (const yOff of [-26, -12, 2, 16, 30]) {
        if (inEllipse(rx, ry, -14, yOff, 10, 5.2, -0.3) || inEllipse(rx, ry, 14, yOff, 10, 5.2, 0.3)) {
          pairs = true;
        }
      }
      insideLeaf = tip || pairs;
      isVein = Math.abs(rx) < 1.1;
      baseRgb = [28, 104, 38];
      break;
    }
  }

  return { insideLeaf, onStem, isVein, baseRgb };
}

function renderSpecimenRgba(
  species: PlantSpeciesClass,
  label: PathologyClass,
  lighting: LightingGroup,
  seed: number,
  angleDeg: number,
  scale = 1
): Uint8Array {
  const width = 128;
  const height = 128;
  const rgba = new Uint8Array(width * height * 4);
  const rand = seededRand(seed);

  const angleRad = (angleDeg * Math.PI) / 180;
  const cosA = Math.cos(angleRad);
  const sinA = Math.sin(angleRad);

  const lesions: Array<{ x: number; y: number; r: number }> = [];
  const lesionCount =
    label === 'Healthy'
      ? 0
      : label === 'Powdery & Sooty Mildew'
      ? 18
      : label === 'Bacterial Canker & Rust'
      ? 11
      : 7;

  for (let k = 0; k < lesionCount; k++) {
    lesions.push({
      x: (rand() - 0.5) * 46,
      y: (rand() - 0.5) * 68,
      r: 3.6 + rand() * 7.2,
    });
  }

  const useNeutralGrayBg = lighting === 'daylight_outdoor' && seed % 2 === 1;

  for (let py = 0; py < height; py++) {
    for (let px = 0; px < width; px++) {
      const idx = (py * width + px) * 4;
      const dx = (px - 64) / scale;
      const dy = (py - 64) / scale;

      const rx = dx * cosA - dy * sinA;
      const ry = dx * sinA + dy * cosA;

      const geom = sampleSpeciesGeometry(species, rx, ry);

      let r = 224;
      let g = 222;
      let b = 216;

      if (lighting === 'dim_cluttered') {
        const noise = (rand() - 0.5) * 32;
        r = 68 + noise;
        g = 58 + noise;
        b = 48 + noise;
      } else if (useNeutralGrayBg) {
        const tex = (rand() - 0.5) * 6;
        r = 158 + tex;
        g = 158 + tex;
        b = 157 + tex;
      } else {
        const tex = (rand() - 0.5) * 12;
        r = 222 + tex;
        g = 218 + tex;
        b = 208 + tex;
      }

      // Subtle botanical shadow offset under leaf edge
      if (!geom.insideLeaf && !geom.onStem) {
        const shadowGeom = sampleSpeciesGeometry(species, rx - 2.2, ry - 2.2);
        if (shadowGeom.insideLeaf) {
          r *= 0.82;
          g *= 0.82;
          b *= 0.82;
        }
      }

      if (geom.insideLeaf || geom.onStem) {
        const [br, bg, bb] = geom.baseRgb;
        const veinGrad = Math.sin(px * 0.35 + py * 0.25) * 6;
        r = geom.isVein ? br + 24 : br + rand() * 14 + veinGrad;
        g = geom.isVein ? bg + 28 : bg + rand() * 18 + veinGrad;
        b = geom.isVein ? bb + 14 : bb + rand() * 10;

        if (label === 'Chlorosis & Leaf Curl') {
          if (!geom.isVein) {
            r = 208 + rand() * 22;
            g = 194 + rand() * 20;
            b = 48 + rand() * 16;
          } else {
            r = 56;
            g = 128;
            b = 42;
          }
        } else if (label === 'Leaf Spot & Blight') {
          for (const l of lesions) {
            const dist = Math.hypot(rx - l.x, ry - l.y);
            if (dist < l.r * 0.72) {
              const ring = Math.sin(dist * 2.5) > 0 ? 18 : 0;
              r = 72 + ring;
              g = 44 + ring;
              b = 26;
            } else if (dist < l.r * 1.18) {
              r = 192;
              g = 180;
              b = 52;
            }
          }
        } else if (label === 'Powdery & Sooty Mildew') {
          for (const l of lesions) {
            const dist = Math.hypot(rx - l.x, ry - l.y);
            if (dist < l.r) {
              const falloff = Math.max(0, 1 - dist / l.r);
              const fuzz = Math.min(1, falloff * (0.65 + rand() * 0.35));
              r = r * (1 - fuzz) + 238 * fuzz;
              g = g * (1 - fuzz) + 240 * fuzz;
              b = b * (1 - fuzz) + 236 * fuzz;
            }
          }
        } else if (label === 'Bacterial Canker & Rust') {
          for (const l of lesions) {
            const dist = Math.hypot(rx - l.x, ry - l.y);
            if (dist < l.r * 0.65) {
              r = 172 + rand() * 22;
              g = 72 + rand() * 16;
              b = 28;
            }
          }
        }
      }

      if (lighting === 'warm_indoor') {
        r = r * 1.14 + 10;
        g = g * 1.02 + 4;
        b = b * 0.78;
      } else if (lighting === 'dim_cluttered') {
        r = r * 0.42;
        g = g * 0.42;
        b = b * 0.42;
      }

      rgba[idx] = Math.max(0, Math.min(255, Math.round(r)));
      rgba[idx + 1] = Math.max(0, Math.min(255, Math.round(g)));
      rgba[idx + 2] = Math.max(0, Math.min(255, Math.round(b)));
      rgba[idx + 3] = 255;
    }
  }

  if (lighting === 'dim_cluttered') {
    const blurred = new Uint8Array(rgba);
    for (let y = 2; y < height - 2; y++) {
      for (let x = 2; x < width - 2; x++) {
        let sr = 0;
        let sg = 0;
        let sb = 0;
        for (let ky = -2; ky <= 2; ky++) {
          for (let kx = -2; kx <= 2; kx++) {
            const kIdx = ((y + ky) * width + (x + kx)) * 4;
            sr += rgba[kIdx];
            sg += rgba[kIdx + 1];
            sb += rgba[kIdx + 2];
          }
        }
        const outIdx = (y * width + x) * 4;
        blurred[outIdx] = Math.round(sr / 25);
        blurred[outIdx + 1] = Math.round(sg / 25);
        blurred[outIdx + 2] = Math.round(sb / 25);
      }
    }
    return blurred;
  }

  return rgba;
}

const SPECIES_DISEASE_MAP: Record<PlantSpeciesClass, [PathologyClass, PathologyClass]> = {
  Mango: ['Healthy', 'Leaf Spot & Blight'],
  Guava: ['Healthy', 'Bacterial Canker & Rust'],
  Hibiscus: ['Healthy', 'Chlorosis & Leaf Curl'],
  Rose: ['Healthy', 'Powdery & Sooty Mildew'],
  Almond: ['Healthy', 'Bacterial Canker & Rust'],
  Pomegranate: ['Healthy', 'Bacterial Canker & Rust'],
  Jackfruit: ['Healthy', 'Leaf Spot & Blight'],
  Neem: ['Healthy', 'Powdery & Sooty Mildew'],
  Jasmine: ['Healthy', 'Leaf Spot & Blight'],
  'Indian Gooseberry (Amla)': ['Healthy', 'Bacterial Canker & Rust'],
  Tomato: ['Healthy', 'Leaf Spot & Blight'],
  Chilli: ['Healthy', 'Chlorosis & Leaf Curl'],
  Brinjal: ['Healthy', 'Leaf Spot & Blight'],
  Banana: ['Healthy', 'Chlorosis & Leaf Curl'],
  'Curry Leaves': ['Healthy', 'Powdery & Sooty Mildew'],
};

export function ensureCalibrationDataset(dataDir: string): DatasetManifestRecord[] {
  const imgDir = path.join(dataDir, 'calibration_dataset');
  const manifestPath = path.join(dataDir, 'manifest.json');
  const versionPath = path.join(dataDir, 'manifest.version');

  let preservedRecords: DatasetManifestRecord[] = [];
  if (fs.existsSync(manifestPath)) {
    try {
      const existing = JSON.parse(fs.readFileSync(manifestPath, 'utf-8')) as DatasetManifestRecord[];
      if (Array.isArray(existing)) {
        const demoRecords = existing.filter(
          (record) =>
            record.source === 'synthetic_demo' ||
            (typeof record.image_url === 'string' && record.image_url.startsWith('/calibration-dataset/'))
        );
        preservedRecords = existing
          .filter((record) => !demoRecords.includes(record))
          .map((record) =>
            record.source
              ? record
              : { ...record, source: 'legacy_unknown' as const }
          );
        if (
          demoRecords.length >= 60 &&
          fs.existsSync(imgDir) &&
          fs.existsSync(versionPath) &&
          fs.readFileSync(versionPath, 'utf-8').trim() === DATASET_SCHEMA_VERSION
        ) {
          let changed = false;
          const tagged = [...existing].map((record) => {
              if (
                typeof record.image_url === 'string' &&
                record.image_url.startsWith('/calibration-dataset/')
              ) {
                if (record.source !== 'synthetic_demo' || record.license !== 'synthetic, self-generated') {
                  changed = true;
                }
                return {
                  ...record,
                  source: 'synthetic_demo' as const,
                  license: 'synthetic, self-generated',
                };
              }
              if (record.source) return record;
              changed = true;
              return { ...record, source: 'legacy_unknown' as const };
          });
          if (changed) {
              fs.writeFileSync(manifestPath, JSON.stringify(tagged, null, 2), 'utf-8');
          }
          return tagged;
        }
      }
    } catch {
      preservedRecords = [];
    }
  }

  fs.mkdirSync(imgDir, { recursive: true });

  const records: DatasetManifestRecord[] = [...preservedRecords];
  let counter = 0;

  // 15 species * 5 plant groups * 2 multi-orientation shots = 150 specimens
  for (let sIdx = 0; sIdx < PLANT_SPECIES_CLASSES.length; sIdx++) {
    const species = PLANT_SPECIES_CLASSES[sIdx];
    const [healthyLabel, diseaseLabel] = SPECIES_DISEASE_MAP[species];

    for (let g = 1; g <= 5; g++) {
      const plantGroupId = `sp_${sIdx + 1}_grp_${g}`;
      const locationGroup = g <= 3 ? 'Bengaluru_Terrace' : 'Pune_Orchard';

      const shots: Array<{ label: PathologyClass; lighting: LightingGroup; device: string; angle: number; scale: number }> =
        g === 1
          ? [
              { label: healthyLabel, lighting: 'daylight_outdoor', device: 'Canon_EOS_Lab', angle: -6, scale: 0.96 },
              { label: diseaseLabel, lighting: 'daylight_outdoor', device: 'Redmi_Note_12', angle: 88, scale: 1.04 },
            ]
          : g === 2
          ? [
              { label: healthyLabel, lighting: 'daylight_outdoor', device: 'Redmi_Note_12', angle: 44, scale: 1.02 },
              { label: diseaseLabel, lighting: 'warm_indoor', device: 'Samsung_A54', angle: -42, scale: 0.94 },
            ]
          : g === 3
          ? [
              { label: diseaseLabel, lighting: 'daylight_outdoor', device: 'Canon_EOS_Lab', angle: 4, scale: 1.0 },
              { label: healthyLabel, lighting: 'warm_indoor', device: 'Samsung_A54', angle: -86, scale: 0.92 },
            ]
          : g === 4
          ? [
              { label: diseaseLabel, lighting: 'daylight_outdoor', device: 'Canon_EOS_Lab', angle: 45, scale: 1.02 },
              { label: healthyLabel, lighting: 'daylight_outdoor', device: 'Redmi_Note_12', angle: 90, scale: 0.98 },
            ]
          : [
              { label: healthyLabel, lighting: 'daylight_outdoor', device: 'Redmi_Note_12', angle: 16, scale: 1.04 },
              { label: diseaseLabel, lighting: 'dim_cluttered', device: 'Redmi_Note_12', angle: -22, scale: 0.95 },
            ];

      for (let shotIdx = 0; shotIdx < shots.length; shotIdx++) {
        counter++;
        const shot = shots[shotIdx];
        const seed = 30000 + sIdx * 1000 + g * 100 + shotIdx * 19;
        const rgba = renderSpecimenRgba(species, shot.label, shot.lighting, seed, shot.angle, shot.scale);
        const pngBuf = encodePng(128, 128, rgba);
        const sha256 = crypto.createHash('sha256').update(pngBuf).digest('hex');

        const filename = `leaf_${String(counter).padStart(3, '0')}.png`;
        fs.writeFileSync(path.join(imgDir, filename), pngBuf);

        const extracted = extractBotanicalFeaturesFromBuffer(rgba, 128, 128);

        records.push({
          image_id: `CAL-${String(counter).padStart(3, '0')}`,
          plant_species: species,
          label: shot.label,
          plant_group_id: plantGroupId,
          capture_device: shot.device,
          location_group: locationGroup,
          lighting_group: shot.lighting,
          annotator: 'botany_team_ml08',
          license: 'synthetic, self-generated',
          image_url: `/calibration-dataset/${filename}`,
          sha256,
          source: 'synthetic_demo',
          blur_variance: extracted.quality.blurVariance,
          mean_brightness: extracted.quality.meanBrightness,
          label_uncertain: false,
          notes: `${species} — ${shot.label} (${shot.lighting}, rot ${shot.angle}°)`,
        });
      }
    }
  }

  // Deliberate duplicate manifest entry for FR-01 deduplication audit verification
  const first = records[0];
  records.push({
    ...first,
    image_id: `CAL-${String(counter + 1).padStart(3, '0')}`,
    notes: 'Deliberate duplicate entry for FR-01 manifest audit verification',
  });

  fs.writeFileSync(manifestPath, JSON.stringify(records, null, 2), 'utf-8');
  fs.writeFileSync(versionPath, DATASET_SCHEMA_VERSION, 'utf-8');
  return records;
}
