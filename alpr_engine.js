/* ==========================================================================
   KMO Universal Local ALPR Engine v4 (alpr_engine.js)
   - 100% on-device browser inference via onnxruntime-web (WASM SIMD, 1 thread)
   - Detector: YOLOv9-t 640px end-to-end (same-origin ./models/, HF 384 fallback)
   - OCR:      CCT-s-v2 global (10 slots x 37 chars + 66 country/region heads)
   - Fixes:
       1. High-recall 640px + 5 overlapping tiles ALWAYS active on wide photos
       2. Pure-JS Sobel tilt estimation + rotated/deskewed cropper (±35°)
       3. Length-aware TTA (no premature early-exit truncation; substring dominance)
       4. Lighting recovery passes (raw, contrast, anti-glare, shadow-lift)
       5. Region-first universal decoder (preserves foreign plates, never clips
          foreign leading "TR" e.g. Trier Germany, supports 4-10 char plates,
          handles special TR plates & Unknown unlisted countries)
       6. HEIC/HEIF decoding via lazy-loaded heic-to
       7. Manual ROI crop reading & persistent Cache API (kmo-alpr-models-v2)
   ========================================================================== */
(function (global) {
  'use strict';

  const MODEL_CACHE_NAME = 'kmo-alpr-models-v3';
  const ORT_WASM_PATH = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  const HEIC_SCRIPT_URL = 'https://cdn.jsdelivr.net/npm/heic-to@1.6.7/dist/iife/heic-to.js';

  const DETECTOR_SOURCES = [
    {
      url: './models/yolo-v9-t-512-license-plates-end2end.onnx',
      label: 'Plaka Bulma Motoru (YOLOv9-t 512, 7.4 MB)',
      detSize: 512
    },
    {
      url: 'https://huggingface.co/sosa123454321/cekicin-plate-tr-onnx/resolve/main/plate_detector_yolov9t_384.onnx',
      label: 'Plaka Bulma Yedeği (YOLOv9-t 384, 7.4 MB)',
      detSize: 384
    }
  ];

  const OCR_SOURCES = [
    {
      url: './models/cct_s_v2_global.onnx',
      label: 'Plaka Okuma Motoru (CCT-s-v2 Global, 5.0 MB)'
    },
    {
      url: 'https://huggingface.co/sosa123454321/cekicin-plate-tr-onnx/resolve/main/plate_ocr_cct_s_v2.onnx',
      label: 'Plaka Okuma Yedeği (CCT-s-v2, 5.0 MB)'
    }
  ];

  const OCR_W = 128;
  const OCR_H = 64;
  const OCR_SLOTS = 10;
  const OCR_ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_';
  const OCR_PAD_IDX = 36;

  const PLATE_REGIONS = [
    'Albania', 'Andorra', 'Argentina', 'Armenia', 'Australia', 'Austria',
    'Azerbaijan', 'Bahrain', 'Belarus', 'Belgium', 'Bosnia and Herzegovina',
    'Brazil', 'Bulgaria', 'Cambodia', 'Canada', 'Croatia', 'Cyprus',
    'Czech Republic', 'Denmark', 'Estonia', 'Finland', 'France', 'Georgia',
    'Germany', 'Gibraltar', 'Greece', 'Guernsey', 'Hungary', 'Iceland',
    'Indonesia', 'Ireland', 'Israel', 'Italy', 'Latvia', 'Liechtenstein',
    'Lithuania', 'Luxembourg', 'Malaysia', 'Malta', 'Mexico', 'Moldova',
    'Monaco', 'Montenegro', 'Netherlands', 'New Zealand', 'North Macedonia',
    'Norway', 'Poland', 'Portugal', 'Qatar', 'Romania', 'San Marino', 'Serbia',
    'Singapore', 'Slovakia', 'Slovenia', 'Spain', 'Sweden', 'Switzerland',
    'Thailand', 'Turkey', 'United States', 'Ukraine', 'United Kingdom',
    'Vietnam', 'Unknown'
  ];

  const REGION_TO_COUNTRY_LABEL = {
    'Albania': 'Arnavutluk (AL)',
    'Andorra': 'Andorra (AND)',
    'Argentina': 'Arjantin (RA)',
    'Armenia': 'Ermenistan (AM)',
    'Australia': 'Avustralya (AUS)',
    'Austria': 'Avusturya (A)',
    'Azerbaijan': 'Azerbaycan (AZ)',
    'Bahrain': 'Bahreyn (BRN)',
    'Belarus': 'Belarus (BY)',
    'Belgium': 'Belçika (B)',
    'Bosnia and Herzegovina': 'Bosna Hersek (BIH)',
    'Brazil': 'Brezilya (BR)',
    'Bulgaria': 'Bulgaristan (BG)',
    'Cambodia': 'Kamboçya (KH)',
    'Canada': 'Kanada (CDN)',
    'Croatia': 'Hırvatistan (HR)',
    'Cyprus': 'Kıbrıs (CY)',
    'Czech Republic': 'Çekya (CZ)',
    'Denmark': 'Danimarka (DK)',
    'Estonia': 'Estonya (EST)',
    'Finland': 'Finlandiya (FIN)',
    'France': 'Fransa (F)',
    'Georgia': 'Gürcistan (GE)',
    'Germany': 'Almanya (D)',
    'Gibraltar': 'Cebelitarık (GBZ)',
    'Greece': 'Yunanistan (GR)',
    'Guernsey': 'Guernsey (GBG)',
    'Hungary': 'Macaristan (H)',
    'Iceland': 'İzlanda (IS)',
    'Indonesia': 'Endonezya (RI)',
    'Ireland': 'İrlanda (IRL)',
    'Israel': 'İsrail (IL)',
    'Italy': 'İtalya (I)',
    'Latvia': 'Letonya (LV)',
    'Liechtenstein': 'Lihtenştayn (FL)',
    'Lithuania': 'Litvanya (LT)',
    'Luxembourg': 'Lüksemburg (L)',
    'Malaysia': 'Malezya (MAL)',
    'Malta': 'Malta (M)',
    'Mexico': 'Meksika (MEX)',
    'Moldova': 'Moldova (MD)',
    'Monaco': 'Monako (MC)',
    'Montenegro': 'Karadağ (MNE)',
    'Netherlands': 'Hollanda (NL)',
    'New Zealand': 'Yeni Zelanda (NZ)',
    'North Macedonia': 'Makedonya (NMK)',
    'Norway': 'Norveç (N)',
    'Poland': 'Polonya (PL)',
    'Portugal': 'Portekiz (P)',
    'Qatar': 'Katar (Q)',
    'Romania': 'Romanya (RO)',
    'San Marino': 'San Marino (RSM)',
    'Serbia': 'Sırbistan (SRB)',
    'Singapore': 'Singapur (SGP)',
    'Slovakia': 'Slovakya (SK)',
    'Slovenia': 'Slovenya (SLO)',
    'Spain': 'İspanya (E)',
    'Sweden': 'İsveç (S)',
    'Switzerland': 'İsviçre (CH)',
    'Thailand': 'Tayland (T)',
    'Turkey': 'Türkiye (TR)',
    'United States': 'ABD (USA)',
    'Ukraine': 'Ukrayna (UA)',
    'United Kingdom': 'İngiltere (UK)',
    'Vietnam': 'Vietnam (VN)',
    'Unknown': 'Bilinmeyen / Yabancı'
  };

  const DIGIT_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const TR_LETTER_CHARS = 'ABCDEFGHIJKLMNOPRSTUVYZ'; // Q, W, X excluded in standard TR
  const TR_LETTER_INDICES = [];
  for (let i = 0; i < TR_LETTER_CHARS.length; i++) {
    const idx = OCR_ALPHABET.indexOf(TR_LETTER_CHARS[i]);
    if (idx >= 0) TR_LETTER_INDICES.push(idx);
  }
  const TR_VALID_LETTERS_RE = /^[ABCDEFGHIJKLMNOPRSTUVYZ]{1,3}$/;

  const TO_DIGIT_MAP = {
    O: '0', Q: '0', D: '0',
    I: '1', L: '1', J: '1',
    Z: '2', S: '5', G: '6', T: '7', B: '8'
  };
  const TO_LETTER_MAP = {
    '0': 'O', '1': 'I', '2': 'Z', '5': 'S', '6': 'G', '8': 'B'
  };

  function countryLabelFor(regionName) {
    return REGION_TO_COUNTRY_LABEL[regionName] || (regionName || 'Bilinmeyen / Yabancı');
  }

  function compactPlate(str) {
    return String(str || '').toUpperCase().replace(/[^A-Z0-9]/g, '');
  }

  function normalizeText(rawText) {
    if (!rawText) return '';
    return String(rawText)
      .toUpperCase()
      .replace(/Ğ/g, 'G')
      .replace(/Ü/g, 'U')
      .replace(/Ş/g, 'S')
      .replace(/İ/g, 'I')
      .replace(/Ö/g, 'O')
      .replace(/Ç/g, 'C')
      .replace(/[-_.,:/\\|\[\]()]+/g, ' ')
      .replace(/[^A-Z0-9\s]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  /* ==========================================================================
     Validation & Formatting (Turkish + Non-Destructive Foreign)
     ========================================================================== */
  function isValidTrCivilPlate(city, letters, num) {
    if (!/^\d{2}$/.test(city)) return false;
    const code = parseInt(city, 10);
    if (code < 1 || code > 81) return false;
    if (!TR_VALID_LETTERS_RE.test(letters)) return false;
    if (!/^\d{2,5}$/.test(num)) return false;
    if (letters.length === 1) return num.length >= 4 && num.length <= 5;
    if (letters.length === 2) return num.length >= 3 && num.length <= 4;
    if (letters.length === 3) return num.length >= 2 && num.length <= 4;
    return false;
  }

  function isValidTrSpecialPlate(city, letters, num) {
    if (!/^\d{2}$/.test(city)) return false;
    const code = parseInt(city, 10);
    if (code < 1 || code > 81) return false;
    // Foreign resident / diplomatic / temporary / special TR series
    if (/^(MA|MZ|MD|ME|MC)$/.test(letters) && /^\d{3,4}$/.test(num)) return true;
    if (/^(CD|CC|CG|CM)$/.test(letters) && /^\d{3,4}$/.test(num)) return true;
    if (letters === 'G' && /^\d{4}$/.test(num)) return true;
    return false;
  }

  function isValidTrPlate(city, letters, num) {
    return isValidTrCivilPlate(city, letters, num) || isValidTrSpecialPlate(city, letters, num);
  }

  // Non-destructive formatter: guaranteed output.replace(/[\s-]/g, '') === raw
  function formatForeignPlate(rawText, regionName) {
    const raw = compactPlate(rawText);
    if (!raw) return '';
    let out = raw;

    switch (regionName) {
      case 'Azerbaijan': {
        const m = raw.match(/^(\d{2})([A-Z]{2})(\d{3})$/);
        if (m) out = `${m[1]} ${m[2]} ${m[3]}`;
        break;
      }
      case 'Bulgaria': {
        const m = raw.match(/^([A-Z]{1,2})(\d{4})([A-Z]{1,2})$/);
        if (m) out = `${m[1]} ${m[2]} ${m[3]}`;
        break;
      }
      case 'Georgia': {
        const m = raw.match(/^([A-Z]{2})(\d{3})([A-Z]{2})$/);
        if (m) out = `${m[1]}-${m[2]}-${m[3]}`;
        break;
      }
      case 'Ukraine': {
        const m = raw.match(/^([A-Z]{2})(\d{4})([A-Z]{2})$/);
        if (m) out = `${m[1]} ${m[2]} ${m[3]}`;
        break;
      }
      case 'Romania': {
        const m = raw.match(/^([A-Z]{1,2})(\d{2,3})([A-Z]{3})$/);
        if (m) out = `${m[1]} ${m[2]} ${m[3]}`;
        break;
      }
      case 'United Kingdom': {
        const m = raw.match(/^([A-Z]{2}\d{2})([A-Z]{3})$/);
        if (m) out = `${m[1]} ${m[2]}`;
        break;
      }
      case 'France':
      case 'Italy': {
        const m = raw.match(/^([A-Z]{2})(\d{3})([A-Z]{2})$/);
        if (m) out = regionName === 'France' ? `${m[1]}-${m[2]}-${m[3]}` : `${m[1]} ${m[2]} ${m[3]}`;
        break;
      }
      case 'Spain': {
        const m = raw.match(/^(\d{4})([A-Z]{3})$/);
        if (m) out = `${m[1]} ${m[2]}`;
        break;
      }
      case 'Greece': {
        const m = raw.match(/^([A-Z]{3})(\d{4})$/);
        if (m) out = `${m[1]}-${m[2]}`;
        break;
      }
      case 'Serbia':
      case 'Croatia':
      case 'North Macedonia': {
        const m = raw.match(/^([A-Z]{2})(\d{3,4})([A-Z]{2})$/);
        if (m) out = `${m[1]} ${m[2]} ${m[3]}`;
        break;
      }
      case 'Germany': {
        // Common pattern: city (1-3 letters) + letters (1-2) + digits (1-4) + optional E/H
        const m = raw.match(/^([A-Z]{1,3})([A-Z]{1,2})(\d{1,4}[EH]?)$/);
        if (m) {
          // Prefer keeping 2-letter city code readable when prefix is ambiguous and total fits
          out = `${m[1]} ${m[2]} ${m[3]}`;
        }
        break;
      }
      case 'Austria': {
        const m = raw.match(/^([A-Z]{1,2})(\d{1,5})([A-Z]{1,2})$/);
        if (m) out = `${m[1]} ${m[2]} ${m[3]}`;
        break;
      }
      case 'Poland': {
        const m = raw.match(/^([A-Z]{2,3})([A-Z0-9]{4,5})$/);
        if (m) out = `${m[1]} ${m[2]}`;
        break;
      }
      case 'Netherlands': {
        const m1 = raw.match(/^(\d{2})([A-Z]{2})(\d{2})$/);
        const m2 = raw.match(/^([A-Z]{2})(\d{2})([A-Z]{2})$/);
        const m3 = raw.match(/^([A-Z]{2})(\d{3})([A-Z])$/);
        const m4 = raw.match(/^([A-Z])(\d{3})([A-Z]{2})$/);
        const m = m1 || m2 || m3 || m4;
        if (m) out = `${m[1]}-${m[2]}-${m[3]}`;
        break;
      }
      case 'Belgium': {
        const m = raw.match(/^(\d)([A-Z]{3})(\d{3})$/);
        if (m) out = `${m[1]}-${m[2]}-${m[3]}`;
        break;
      }
      default: {
        // Generic readable split at letter<->digit boundaries only if natural (2-3 groups)
        const groups = raw.match(/[A-Z]+|\d+/g);
        if (groups && groups.length >= 2 && groups.length <= 4) {
          out = groups.join(' ');
        }
        break;
      }
    }

    // Safety invariant: never drop or alter a single alphanumeric character
    if (compactPlate(out) !== raw) return raw;
    return out;
  }

  function convertGroup(raw, map) {
    let out = '';
    let edits = 0;
    for (let i = 0; i < raw.length; i++) {
      const ch = raw[i];
      const mapped = map[ch];
      if (mapped) {
        out += mapped;
        edits++;
      } else {
        out += ch;
      }
    }
    return { text: out, edits };
  }

  function evaluateTrCandidate(rawCity, rawLetters, rawNum, bonus) {
    const realLetterCount = (rawLetters.match(/[A-Z]/g) || []).length;
    if (realLetterCount === 0) return null;
    if (rawLetters.length >= 2 && realLetterCount < rawLetters.length - 1) return null;
    const c = convertGroup(rawCity, TO_DIGIT_MAP);
    const l = convertGroup(rawLetters, TO_LETTER_MAP);
    const n = convertGroup(rawNum, TO_DIGIT_MAP);
    if (!isValidTrPlate(c.text, l.text, n.text)) return null;
    const edits = c.edits + l.edits + n.edits;
    if (edits > 2) return null;
    const totalLen = c.text.length + l.text.length + n.text.length;
    const exact = edits === 0;
    let score = 100 + (bonus || 0) - edits * 16 + totalLen * 2.0 + (exact ? 16 : 0);
    return { plate: `${c.text} ${l.text} ${n.text}`, score, edits, exact };
  }

  function extractTurkishPlateDetailed(rawText) {
    const base = normalizeText(rawText).replace(/\bTR\b/g, ' ').replace(/\s+/g, ' ').trim();
    if (!base) return null;
    const variants = [base];
    const stripped = base.replace(/^TR(?=[0-9OQDI]{2})/i, '').trim();
    if (stripped && stripped !== base) variants.push(stripped);

    let best = null;
    const consider = (cand) => {
      if (cand && (!best || cand.score > best.score)) best = cand;
    };

    for (let v = 0; v < variants.length; v++) {
      const normalized = variants[v];
      const tokens = normalized.split(' ').filter(Boolean);
      for (let i = 0; i <= tokens.length - 3; i++) {
        const t1 = tokens[i], t2 = tokens[i + 1], t3 = tokens[i + 2];
        if (t1.length === 2 && t2.length >= 1 && t2.length <= 3 && t3.length >= 2 && t3.length <= 5) {
          consider(evaluateTrCandidate(t1, t2, t3, tokens.length === 3 ? 42 : 26));
        }
      }
      if (tokens.length === 2) {
        const p1 = tokens[0], p2 = tokens[1];
        if (p1.length >= 3 && p1.length <= 5 && p2.length >= 2 && p2.length <= 5) {
          consider(evaluateTrCandidate(p1.slice(0, 2), p1.slice(2), p2, 12));
        }
        if (p1.length === 2 && p2.length >= 3 && p2.length <= 7) {
          for (let ll = 1; ll <= 3; ll++) {
            const np = p2.slice(ll);
            if (np.length >= 2 && np.length <= 5) {
              consider(evaluateTrCandidate(p1, p2.slice(0, ll), np, 12));
            }
          }
        }
      }
      const compact = normalized.replace(/\s+/g, '');
      for (let start = 0; start <= compact.length - 6; start++) {
        for (let ll = 1; ll <= 3; ll++) {
          const le = start + 2 + ll;
          if (le >= compact.length) break;
          for (let nl = 5; nl >= 2; nl--) {
            const ne = le + nl;
            if (ne > compact.length) continue;
            const bonus = (start === 0 && ne === compact.length) ? 14 : 0;
            consider(evaluateTrCandidate(compact.slice(start, start + 2), compact.slice(start + 2, le), compact.slice(le, ne), bonus));
          }
        }
      }
    }
    return best;
  }

  function extractForeignPlateFallback(rawText) {
    const cleaned = normalizeText(rawText);
    if (!cleaned) return null;
    const compact = cleaned.replace(/\s+/g, '');
    if (compact.length < 4 || compact.length > 12) return null;
    if (!/[A-Z]/.test(compact) && !/\d/.test(compact)) return null;
    const tokens = cleaned.split(' ').filter(t => t.length >= 1);
    const out = (tokens.length >= 2 && tokens.length <= 4) ? tokens.join(' ') : compact;
    return {
      plate: out,
      rawText: compact,
      compact,
      score: 40,
      edits: 0,
      exact: false,
      isForeign: true,
      region: 'Unknown',
      regionProb: 0,
      countryLabel: countryLabelFor('Unknown')
    };
  }

  /* ==========================================================================
     ONNX Probability Utilities & Universal Region-First Decoder
     ========================================================================== */
  function ensureSoftmaxProbs(arr, offset, len) {
    let sum = 0;
    let hasNeg = false;
    let maxVal = -Infinity;
    for (let i = 0; i < len; i++) {
      const v = arr[offset + i];
      if (v < -1e-5) hasNeg = true;
      if (v > maxVal) maxVal = v;
      sum += v;
    }
    const out = new Float32Array(len);
    if (!hasNeg && sum > 0.96 && sum < 1.04) {
      const inv = sum > 0 ? 1.0 / sum : 1.0;
      for (let i = 0; i < len; i++) out[i] = Math.max(0, arr[offset + i] * inv);
      return out;
    }
    let expSum = 0;
    for (let i = 0; i < len; i++) {
      const e = Math.exp(arr[offset + i] - maxVal);
      out[i] = e;
      expSum += e;
    }
    const inv = expSum > 0 ? 1.0 / expSum : 1.0;
    for (let i = 0; i < len; i++) out[i] *= inv;
    return out;
  }

  function argmax(probs) {
    let bestIdx = 0;
    let bestVal = -1;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] > bestVal) {
        bestVal = probs[i];
        bestIdx = i;
      }
    }
    return { idx: bestIdx, prob: bestVal };
  }

  function bestNonPadAt(probs) {
    let bestIdx = 0;
    let bestVal = -1;
    for (let i = 0; i < OCR_PAD_IDX; i++) {
      if (probs[i] > bestVal) {
        bestVal = probs[i];
        bestIdx = i;
      }
    }
    return { idx: bestIdx, ch: OCR_ALPHABET[bestIdx], prob: bestVal };
  }

  function bestDigitAt(slotProb) {
    let bestIdx = 0;
    let bestP = -1;
    for (let i = 0; i < DIGIT_INDICES.length; i++) {
      const idx = DIGIT_INDICES[i];
      if (slotProb[idx] > bestP) {
        bestP = slotProb[idx];
        bestIdx = idx;
      }
    }
    return { ch: OCR_ALPHABET[bestIdx], prob: bestP, idx: bestIdx };
  }

  function bestLetterAt(slotProb) {
    let bestIdx = 10;
    let bestP = -1;
    for (let i = 0; i < TR_LETTER_INDICES.length; i++) {
      const idx = TR_LETTER_INDICES[i];
      if (slotProb[idx] > bestP) {
        bestP = slotProb[idx];
        bestIdx = idx;
      }
    }
    return { ch: OCR_ALPHABET[bestIdx], prob: bestP, idx: bestIdx };
  }

  function bestCityPair(p0, p1) {
    let bestCity = '01';
    let bestLog = -Infinity;
    for (let code = 1; code <= 81; code++) {
      const d0 = Math.floor(code / 10);
      const d1 = code % 10;
      const lp = Math.log(Math.max(1e-6, p0[d0])) + Math.log(Math.max(1e-6, p1[d1]));
      if (lp > bestLog) {
        bestLog = lp;
        bestCity = String(code).padStart(2, '0');
      }
    }
    return { text: bestCity, logProb: bestLog };
  }

  function getTopRegions(regProbs, k) {
    const items = [];
    for (let i = 0; i < PLATE_REGIONS.length; i++) {
      items.push({ region: PLATE_REGIONS[i], prob: regProbs[i] || 0 });
    }
    items.sort((a, b) => b.prob - a.prob);
    return items.slice(0, k || 3);
  }

  function buildCharConfs(formattedPlate, rawCharConfs) {
    const out = [];
    let ci = 0;
    for (let i = 0; i < formattedPlate.length; i++) {
      const ch = formattedPlate[i];
      if (ch === ' ' || ch === '-') {
        out.push({ ch, prob: 1, sep: true });
      } else {
        out.push({ ch, prob: rawCharConfs[ci] != null ? rawCharConfs[ci] : 0, sep: false });
        ci++;
      }
    }
    return out;
  }

  function extractActiveSlots(slotProbs, rescueEdges) {
    const isActive = new Array(slotProbs.length).fill(false);
    const chosen = new Array(slotProbs.length).fill(null);

    for (let s = 0; s < slotProbs.length; s++) {
      const am = argmax(slotProbs[s]);
      if (am.idx !== OCR_PAD_IDX && am.prob >= 0.12) {
        isActive[s] = true;
        chosen[s] = { probs: slotProbs[s], topIdx: am.idx, topChar: OCR_ALPHABET[am.idx], topProb: am.prob, rescued: false };
      }
    }

    if (rescueEdges) {
      let first = isActive.indexOf(true);
      let last = isActive.lastIndexOf(true);
      if (first > 0) {
        const left = first - 1;
        const padP = slotProbs[left][OCR_PAD_IDX];
        const alt = bestNonPadAt(slotProbs[left]);
        if (padP < 0.68 && alt.prob >= 0.24) {
          isActive[left] = true;
          chosen[left] = { probs: slotProbs[left], topIdx: alt.idx, topChar: alt.ch, topProb: alt.prob, rescued: true };
        }
      }
      if (last >= 0 && last < slotProbs.length - 1) {
        const right = last + 1;
        const padP = slotProbs[right][OCR_PAD_IDX];
        const alt = bestNonPadAt(slotProbs[right]);
        if (padP < 0.68 && alt.prob >= 0.24) {
          isActive[right] = true;
          chosen[right] = { probs: slotProbs[right], topIdx: alt.idx, topChar: alt.ch, topProb: alt.prob, rescued: true };
        }
      }
    }

    const active = [];
    let firstSlot = -1;
    let lastSlot = -1;
    for (let s = 0; s < slotProbs.length; s++) {
      if (isActive[s]) {
        if (firstSlot === -1) firstSlot = s;
        lastSlot = s;
        active.push(chosen[s]);
      }
    }
    active._firstSlot = firstSlot;
    active._lastSlot = lastSlot;
    return active;
  }

  function decodeTrFromActiveSlots(activeSlots, allowStripTr, regionName, regionProb, topRegions) {
    let rawText = '';
    for (let i = 0; i < activeSlots.length; i++) rawText += activeSlots[i].topChar;

    const startOffsets = [0];
    // Protect German Trier plates ("TR AB 123"): only strip leading "TR" when followed by 2 digits
    if (allowStripTr && activeSlots.length >= 9 && rawText.startsWith('TR') && /^\d{2}/.test(rawText.slice(2))) {
      startOffsets.push(2);
    }

    let bestTr = null;
    for (let o = 0; o < startOffsets.length; o++) {
      const off = startOffsets[o];
      const slice = activeSlots.slice(off);
      const n = slice.length;
      if (n < 6 || n > 9) continue;

      for (let letLen = 1; letLen <= 3; letLen++) {
        const numLen = n - 2 - letLen;
        if (numLen < 2 || numLen > 5) continue;

        const city = bestCityPair(slice[0].probs, slice[1].probs);
        let letters = '';
        let nums = '';
        let logProb = city.logProb;
        let edits = 0;
        const rawConfs = [
          slice[0].probs[parseInt(city.text[0], 10)],
          slice[1].probs[parseInt(city.text[1], 10)]
        ];
        if (slice[0].topChar !== city.text[0]) edits++;
        if (slice[1].topChar !== city.text[1]) edits++;

        for (let i = 0; i < letLen; i++) {
          const sl = slice[2 + i];
          const bl = bestLetterAt(sl.probs);
          letters += bl.ch;
          rawConfs.push(bl.prob);
          logProb += Math.log(Math.max(1e-6, bl.prob));
          if (sl.topChar !== bl.ch) edits++;
        }

        for (let i = 0; i < numLen; i++) {
          const sl = slice[2 + letLen + i];
          const bd = bestDigitAt(sl.probs);
          nums += bd.ch;
          rawConfs.push(bd.prob);
          logProb += Math.log(Math.max(1e-6, bd.prob));
          if (sl.topChar !== bd.ch) edits++;
        }

        if (!isValidTrPlate(city.text, letters, nums)) continue;

        const avgLogProb = logProb / n;
        const avgProb = Math.exp(avgLogProb);
        let minSlotP = 1;
        for (let k = 0; k < rawConfs.length; k++) {
          if (rawConfs[k] < minSlotP) minSlotP = rawConfs[k];
        }
        const trBonus = (regionName === 'Turkey' ? 0.08 : 0) + (off > 0 ? -0.03 : 0);
        const score = avgLogProb + trBonus - edits * 0.14;

        if (!bestTr || score > bestTr.score) {
          const formatted = `${city.text} ${letters} ${nums}`;
          bestTr = {
            plate: formatted,
            rawText: slice.map(x => x.topChar).join(''),
            compact: `${city.text}${letters}${nums}`,
            score,
            ocrConf: avgProb,
            minSlotP,
            charConfs: buildCharConfs(formatted, rawConfs),
            edits,
            exact: edits === 0,
            region: regionName === 'Unknown' ? 'Turkey' : (regionName || 'Turkey'),
            regionProb: regionProb || 0,
            topRegions: topRegions || [],
            countryLabel: countryLabelFor(regionName === 'Unknown' ? 'Turkey' : (regionName || 'Turkey')),
            isForeign: false
          };
        }
      }
    }
    return bestTr;
  }

  function decodeForeignFromActiveSlots(activeSlots, regionName, regionProb, topRegions) {
    if (activeSlots.length < 4 || activeSlots.length > 10) return null;
    let rawText = '';
    let logSum = 0;
    let minSlotP = 1;
    const rawConfs = [];
    for (let i = 0; i < activeSlots.length; i++) {
      rawText += activeSlots[i].topChar;
      const p = activeSlots[i].topProb;
      rawConfs.push(p);
      logSum += Math.log(Math.max(1e-6, p));
      if (p < minSlotP) minSlotP = p;
    }
    const avgLogProb = logSum / activeSlots.length;
    const avgProb = Math.exp(avgLogProb);
    const formatted = formatForeignPlate(rawText, regionName);
    return {
      plate: formatted,
      rawText,
      compact: rawText,
      score: avgLogProb + (regionName && regionName !== 'Unknown' ? 0.04 : 0),
      ocrConf: avgProb,
      minSlotP,
      charConfs: buildCharConfs(formatted, rawConfs),
      edits: 0,
      exact: true,
      region: regionName || 'Unknown',
      regionProb: regionProb || 0,
      topRegions: topRegions || [],
      countryLabel: countryLabelFor(regionName || 'Unknown'),
      isForeign: true
    };
  }

  function decodePlateUniversalFromProbs(slotProbs, regionName, regionProb, topRegions, options) {
    const opts = options || {};
    const hasBlueStrip = Boolean(opts.hasBlueStrip);
    const active = extractActiveSlots(slotProbs, false);
    if (active.length < 4) return null;

    // Edge-clear check: safe for 1-pass fast exit only when both margins are definitively empty/confident
    const firstSlot = active._firstSlot >= 0 ? active._firstSlot : 0;
    const lastSlot = active._lastSlot >= 0 ? active._lastSlot : (slotProbs.length - 1);
    const leftClear = firstSlot === 0
      ? (active[0].topProb >= 0.90)
      : (slotProbs[firstSlot - 1][OCR_PAD_IDX] >= 0.92);
    const rightClear = (lastSlot < slotProbs.length - 1) && (slotProbs[lastSlot + 1][OCR_PAD_IDX] >= 0.92);
    const edgeClear = Boolean(leftClear && rightClear);

    const rawText = active.map(s => s.topChar).join('');
    const hasQwx = active.some(s => (s.topChar === 'Q' || s.topChar === 'W' || s.topChar === 'X') && s.topProb >= 0.58);
    const allowStripTr = (regionName === 'Turkey' || hasBlueStrip);
    const trCand = decodeTrFromActiveSlots(active, allowStripTr, regionName, regionProb, topRegions);
    const isExactTrSyntax = Boolean(trCand && trCand.edits === 0 && !hasQwx);
    const isLikelyAzerbaijan = Boolean(
      regionName === 'Azerbaijan' &&
      regionProb >= 0.85 &&
      !hasBlueStrip &&
      /^\d{2}[A-Z]{2}\d{3}$/.test(rawText)
    );

    // 1. Azerbaijan flag plates (white/red/blue/green band, no left blue EU strip) with XX YY ZZZ syntax
    if (isLikelyAzerbaijan) {
      const az = decodeForeignFromActiveSlots(active, 'Azerbaijan', regionProb, topRegions);
      if (az && az.ocrConf >= 0.40) return { ...az, hasBlueStrip, edgeClear };
    }

    // 2. Exact Turkish grammar priority (stops EU blue-strip Turkish plates from flipping to Poland/etc.)
    if (isExactTrSyntax) {
      const strongForeignOverride = Boolean(
        regionName &&
        regionName !== 'Turkey' &&
        regionName !== 'Unknown' &&
        regionProb >= 0.90 &&
        !hasBlueStrip
      );
      if (!strongForeignOverride) {
        if (regionName === 'Turkey' || hasBlueStrip) {
          const rescued = extractActiveSlots(slotProbs, true);
          if (rescued.length > active.length) {
            const rTr = decodeTrFromActiveSlots(rescued, true, regionName, regionProb, topRegions);
            if (rTr && rTr.exact && rTr.minSlotP >= 0.52 && rTr.ocrConf >= 0.72) {
              return { ...rTr, isForeign: false, region: 'Turkey', countryLabel: countryLabelFor('Turkey'), hasBlueStrip, edgeClear };
            }
          }
        }
        return { ...trCand, isForeign: false, region: 'Turkey', countryLabel: countryLabelFor('Turkey'), hasBlueStrip, edgeClear };
      }
    }

    // 3. Clearly foreign plate (Q/W/X or confident non-Turkish region head)
    if (hasQwx || (regionName && regionName !== 'Turkey' && regionName !== 'Unknown' && regionProb >= 0.52)) {
      const f = decodeForeignFromActiveSlots(active, regionName, regionProb, topRegions);
      if (f && f.ocrConf >= 0.40) return { ...f, hasBlueStrip, edgeClear };
    }

    // 4. Strong Turkish match with up to 1 visual edit
    if (
      trCand && (
        regionName === 'Turkey' ||
        (hasBlueStrip && trCand.edits <= 1 && trCand.ocrConf >= 0.72) ||
        (trCand.edits <= 1 && trCand.ocrConf >= 0.78 && !(rawText.startsWith('99') && trCand.compact.startsWith('09')))
      )
    ) {
      return { ...trCand, isForeign: false, region: 'Turkey', countryLabel: countryLabelFor('Turkey'), hasBlueStrip, edgeClear };
    }

    // 5. Unknown / unlisted foreign plates (Iraq, Syria, Iran, Russia, diplomatic...) — never discard!
    const fallbackForeign = decodeForeignFromActiveSlots(active, regionName || 'Unknown', regionProb || 0, topRegions);
    if (fallbackForeign && fallbackForeign.ocrConf >= 0.40) {
      return { ...fallbackForeign, hasBlueStrip, edgeClear };
    }

    return trCand ? { ...trCand, hasBlueStrip, edgeClear } : null;
  }

  function detectLeftBlueStripFromRgba(data, w, h) {
    if (!data || w < 32 || h < 16) return { hasBlueStrip: false, blueCols: 0 };
    const scanW = Math.min(w, Math.max(12, Math.floor(w * 0.22)));
    const y0 = Math.floor(h * 0.06);
    const y1 = Math.max(y0 + 1, Math.floor(h * 0.94));
    const colH = y1 - y0;
    let blueCols = 0;
    for (let x = 0; x < scanW; x++) {
      let bluePx = 0;
      for (let y = y0; y < y1; y++) {
        const idx = (y * w + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];
        const stdBlue = (b > 80 && (b - r) > 32 && (b - g) > 14);
        const dimNightBlue = (b > 52 && b > r * 1.28 && b > g * 1.10 && (b - r) > 16);
        const flashPaleBlue = (b > 175 && (b - r) > 22 && (b - g) > 10);
        if (stdBlue || dimNightBlue || flashPaleBlue) bluePx++;
      }
      if (bluePx >= colH * 0.38) blueCols++;
    }
    return { hasBlueStrip: blueCols >= 4, blueCols };
  }

  function analyzeSceneLighting(canvas) {
    if (!canvas || canvas.width < 16 || canvas.height < 16) {
      return { meanLuma: 128, darkRatio: 0, blownRatio: 0, isNightOrHighContrast: false };
    }
    const w = canvas.width;
    const h = canvas.height;
    const stepX = Math.max(1, Math.floor(w / 96));
    const stepY = Math.max(1, Math.floor(h / 96));
    const data = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
    let sum = 0;
    let dark = 0;
    let blown = 0;
    let count = 0;
    for (let y = 0; y < h; y += stepY) {
      const row = y * w;
      for (let x = 0; x < w; x += stepX) {
        const idx = (row + x) * 4;
        const luma = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
        sum += luma;
        if (luma < 55) dark++;
        else if (luma > 235) blown++;
        count++;
      }
    }
    if (count === 0) return { meanLuma: 128, darkRatio: 0, blownRatio: 0, isNightOrHighContrast: false };
    const meanLuma = sum / count;
    const darkRatio = dark / count;
    const blownRatio = blown / count;
    const isNightOrHighContrast = (meanLuma < 85) || (darkRatio > 0.45) || (darkRatio > 0.25 && blownRatio > 0.02);
    return { meanLuma, darkRatio, blownRatio, isNightOrHighContrast };
  }

  function buildNightRecoveryCanvas(sourceCanvas) {
    const scaled = downscaleToCanvas(sourceCanvas, 960);
    const w = scaled.width;
    const h = scaled.height;
    const ctx = scaled.getContext('2d', { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;

    // Tone-map: lift deep shadows (gamma 0.58) while expanding contrast inside blown highlights (210..255)
    const lut = new Uint8Array(256);
    for (let i = 0; i < 256; i++) {
      let v;
      if (i <= 210) {
        v = Math.pow(i / 210, 0.58) * 212;
      } else {
        // Compress bright peak subtly & keep detail separated from pure white
        v = 196 + ((i - 210) / 45) * 52;
      }
      lut[i] = v < 0 ? 0 : (v > 255 ? 255 : Math.round(v));
    }

    for (let i = 0; i < d.length; i += 4) {
      d[i] = lut[d[i]];
      d[i + 1] = lut[d[i + 1]];
      d[i + 2] = lut[d[i + 2]];
    }

    // Mild unsharp pass to make dark/glare edges crisp for YOLO
    const copy = new Uint8ClampedArray(d);
    const stride = w * 4;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = (y * w + x) * 4;
        for (let c = 0; c < 3; c++) {
          const ctr = copy[idx + c];
          const avg = (copy[idx - stride + c] + copy[idx + stride + c] + copy[idx - 4 + c] + copy[idx + 4 + c]) * 0.25;
          const v = ctr + (ctr - avg) * 0.35;
          d[idx + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
        }
      }
    }

    ctx.putImageData(imgData, 0, 0);
    return scaled;
  }

  function applyInnerPlateWhiteBalance(d, w, h, pctValue) {
    const x0 = Math.floor(w * 0.18);
    const x1 = Math.max(x0 + 1, Math.floor(w * 0.82));
    const y0 = Math.floor(h * 0.18);
    const y1 = Math.max(y0 + 1, Math.floor(h * 0.82));
    const hr = new Uint32Array(256);
    const hg = new Uint32Array(256);
    const hb = new Uint32Array(256);
    let innerCount = 0;
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        const idx = (row + x) * 4;
        hr[d[idx]]++;
        hg[d[idx + 1]]++;
        hb[d[idx + 2]]++;
        innerCount++;
      }
    }
    if (innerCount === 0) return;
    const target = innerCount * (pctValue || 0.92);
    const findPct = (hist) => {
      let cum = 0;
      for (let v = 0; v < 256; v++) {
        cum += hist[v];
        if (cum >= target) return v;
      }
      return 255;
    };
    const wR = Math.max(85, findPct(hr));
    const wG = Math.max(85, findPct(hg));
    const wB = Math.max(85, findPct(hb));
    const sR = Math.min(2.6, 232 / wR);
    const sG = Math.min(2.6, 232 / wG);
    const sB = Math.min(2.6, 232 / wB);
    for (let i = 0; i < d.length; i += 4) {
      d[i] = Math.min(255, Math.max(0, d[i] * sR));
      d[i + 1] = Math.min(255, Math.max(0, d[i + 1] * sG));
      d[i + 2] = Math.min(255, Math.max(0, d[i + 2] * sB));
    }
  }

  function applyLuminanceContrastStretch(d, grays, w, h, lowPct, highPct, gamma) {
    const { pLow, pHigh } = computePercentiles(grays, w, h, lowPct, highPct);
    const span = Math.max(20, pHigh - pLow);
    const gm = gamma || 1.0;
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      const yOld = Math.max(1, 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
      let norm = (yOld - pLow) / span;
      if (norm < 0) norm = 0;
      else if (norm > 1) norm = 1;
      const yNew = gm === 1.0 ? (norm * 255) : (Math.pow(norm, gm) * 255);
      // Scale RGB proportionally by luminance ratio (NO per-channel pLow subtraction -> zero neon clipping!)
      const ratio = yNew / Math.max(4, yOld);
      let rr = d[i] * ratio;
      let gg = d[i + 1] * ratio;
      let bb = d[i + 2] * ratio;
      const maxC = Math.max(rr, gg, bb);
      if (maxC > 255) {
        // Soft highlight roll-off toward neutral yNew prevents hue clipping
        const blend = Math.min(1, (maxC - 255) / 80);
        rr = Math.min(255, rr * (1 - blend) + yNew * blend);
        gg = Math.min(255, gg * (1 - blend) + yNew * blend);
        bb = Math.min(255, bb * (1 - blend) + yNew * blend);
      }
      d[i] = rr < 0 ? 0 : (rr > 255 ? 255 : rr);
      d[i + 1] = gg < 0 ? 0 : (gg > 255 ? 255 : gg);
      d[i + 2] = bb < 0 ? 0 : (bb > 255 ? 255 : bb);
    }
  }

  function applyRetinexGlareMode(canvas) {
    const w = canvas.width;
    const h = canvas.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;
    const len = w * h;

    // 1) Neutralize yellow sodium lamp cast using inner plate area (ignores colored bumpers!)
    applyInnerPlateWhiteBalance(d, w, h, 0.90);

    const luma = new Float32Array(len);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      luma[p] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    }

    // 2) Fast O(W*H) separable box blur (radius 11) to estimate local illumination map
    const r = Math.min(11, Math.max(3, Math.floor(Math.min(w, h) * 0.22)));
    const tmp = new Float32Array(len);
    const bg = new Float32Array(len);

    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      let cnt = 0;
      for (let x = 0; x <= Math.min(w - 1, r); x++) { acc += luma[row + x]; cnt++; }
      for (let x = 0; x < w; x++) {
        tmp[row + x] = acc / cnt;
        const addX = x + r + 1;
        const remX = x - r;
        if (addX < w) { acc += luma[row + addX]; cnt++; }
        if (remX >= 0) { acc -= luma[row + remX]; cnt--; }
      }
    }

    for (let x = 0; x < w; x++) {
      let acc = 0;
      let cnt = 0;
      for (let y = 0; y <= Math.min(h - 1, r); y++) { acc += tmp[y * w + x]; cnt++; }
      for (let y = 0; y < h; y++) {
        bg[y * w + x] = acc / cnt;
        const addY = y + r + 1;
        const remY = y - r;
        if (addY < h) { acc += tmp[addY * w + x]; cnt++; }
        if (remY >= 0) { acc -= tmp[remY * w + x]; cnt--; }
      }
    }

    // 3) Normalize by local illumination + gently desaturate (30%) so thin digit strokes stay intact
    const grays = new Uint8Array(len);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      const scale = 215.0 / Math.max(42.0, bg[p]);
      let rr = Math.min(255, Math.max(0, d[i] * scale));
      let gg = Math.min(255, Math.max(0, d[i + 1] * scale));
      let bb = Math.min(255, Math.max(0, d[i + 2] * scale));
      const yVal = 0.299 * rr + 0.587 * gg + 0.114 * bb;
      rr = rr * 0.70 + yVal * 0.30;
      gg = gg * 0.70 + yVal * 0.30;
      bb = bb * 0.70 + yVal * 0.30;
      d[i] = rr;
      d[i + 1] = gg;
      d[i + 2] = bb;
      grays[p] = Math.round(yVal);
    }

    // 4) Luminance-preserving stretch (NO per-channel pLow subtraction -> no radioactive neon yellow/red!)
    applyLuminanceContrastStretch(d, grays, w, h, 0.02, 0.98, 1.0);
    ctx.putImageData(imgData, 0, 0);
    return canvas;
  }

  function detectLeftBlueStrip(canvas) {
    if (!canvas || canvas.width < 32 || canvas.height < 16) return { hasBlueStrip: false, blueCols: 0 };
    const data = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, canvas.width, canvas.height).data;
    return detectLeftBlueStripFromRgba(data, canvas.width, canvas.height);
  }

  /* ==========================================================================
     Image Loading (EXIF + HEIC), Tilt Estimation & Multi-Variant Cropping
     ========================================================================== */
  let heicScriptPromise = null;

  function loadHeicTo() {
    if (global.HeicTo && typeof global.HeicTo.heicTo === 'function') return Promise.resolve(global.HeicTo);
    if (typeof global.heicTo === 'function') return Promise.resolve({ heicTo: global.heicTo });
    if (heicScriptPromise) return heicScriptPromise;
    heicScriptPromise = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = HEIC_SCRIPT_URL;
      s.async = true;
      s.crossOrigin = 'anonymous';
      s.onload = () => {
        if (global.HeicTo && typeof global.HeicTo.heicTo === 'function') resolve(global.HeicTo);
        else if (typeof global.heicTo === 'function') resolve({ heicTo: global.heicTo });
        else reject(new Error('HEIC çözücü başlatılamadı.'));
      };
      s.onerror = () => {
        heicScriptPromise = null;
        reject(new Error('HEIC dönüştürücü yüklenemedi.'));
      };
      document.head.appendChild(s);
    });
    return heicScriptPromise;
  }

  function isHeicFile(file) {
    if (!file) return false;
    const name = String(file.name || '').toLowerCase();
    const type = String(file.type || '').toLowerCase();
    return type.includes('heic') || type.includes('heif') || name.endsWith('.heic') || name.endsWith('.heif');
  }

  async function loadImageSource(file) {
    let targetBlob = file;
    if (isHeicFile(file)) {
      const mod = await loadHeicTo();
      targetBlob = await mod.heicTo({ blob: file, type: 'image/jpeg', quality: 0.92 });
    }
    if (typeof global.createImageBitmap === 'function') {
      try {
        return await global.createImageBitmap(targetBlob, { imageOrientation: 'from-image' });
      } catch (e) {
        try {
          return await global.createImageBitmap(targetBlob);
        } catch (e2) {}
      }
    }
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('Dosya okunamadı.'));
      reader.readAsDataURL(targetBlob);
    });
    return await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Görüntü çözümlenemedi.'));
      img.src = dataUrl;
    });
  }

  function downscaleToCanvas(source, maxDim) {
    const srcW = source.videoWidth || source.naturalWidth || source.width;
    const srcH = source.videoHeight || source.naturalHeight || source.height;
    const limit = maxDim || 1280;
    const longest = Math.max(srcW, srcH);
    const scale = longest > limit ? limit / longest : 1;
    const dw = Math.max(16, Math.round(srcW * scale));
    const dh = Math.max(16, Math.round(srcH * scale));
    const c = document.createElement('canvas');
    c.width = dw;
    c.height = dh;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(source, 0, 0, dw, dh);
    return c;
  }

  function computePercentiles(grays, w, h, lowPct, highPct) {
    const hist = new Uint32Array(256);
    const x0 = Math.floor(w * 0.04);
    const x1 = Math.max(x0 + 1, Math.floor(w * 0.96));
    const y0 = Math.floor(h * 0.06);
    const y1 = Math.max(y0 + 1, Math.floor(h * 0.94));
    let total = 0;
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        hist[grays[row + x]]++;
        total++;
      }
    }
    if (total === 0) return { pLow: 0, pHigh: 255 };
    const loT = total * lowPct;
    const hiT = total * highPct;
    let cum = 0;
    let pLow = 0;
    let pHigh = 255;
    let gotLo = false;
    for (let i = 0; i < 256; i++) {
      cum += hist[i];
      if (!gotLo && cum >= loT) { pLow = i; gotLo = true; }
      if (cum >= hiT) { pHigh = i; break; }
    }
    if (pHigh - pLow < 20) {
      pLow = Math.max(0, pLow - 12);
      pHigh = Math.min(255, pHigh + 12);
    }
    return { pLow, pHigh };
  }

  function applyWhiteBalanceSharpMode(canvas) {
    const w = canvas.width;
    const h = canvas.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;
    const len = w * h;

    // Sample white balance strictly from inner plate area (ignores red/dark bumpers)
    applyInnerPlateWhiteBalance(d, w, h, 0.92);

    const grays = new Uint8Array(len);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      grays[p] = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
    }

    // Luminance-preserving contrast stretch (prevents neon red/yellow channel clipping)
    applyLuminanceContrastStretch(d, grays, w, h, 0.03, 0.96, 1.0);

    // Crisp, halo-free unsharp deblur for mild motion blur in night photos
    const copy = new Uint8ClampedArray(d);
    const stride = w * 4;
    const sharpAmt = 0.55;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = (y * w + x) * 4;
        for (let c = 0; c < 3; c++) {
          const ctr = copy[idx + c];
          const blur = (
            copy[idx - stride + c] + copy[idx + stride + c] +
            copy[idx - 4 + c] + copy[idx + 4 + c] + ctr * 4
          ) * 0.125;
          const v = ctr + (ctr - blur) * sharpAmt;
          d[idx + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
        }
      }
    }

    ctx.putImageData(imgData, 0, 0);
    return canvas;
  }

  function applyLightingMode(canvas, mode) {
    if (!mode || mode === 'raw') return canvas;
    if (mode === 'retinex-glare') return applyRetinexGlareMode(canvas);
    if (mode === 'wb-sharp') return applyWhiteBalanceSharpMode(canvas);
    const w = canvas.width;
    const h = canvas.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;
    const grays = new Uint8Array(w * h);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      grays[p] = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
    }

    let lowPct = 0.03, highPct = 0.95, gamma = 1.0, sharpAmt = 0;
    if (mode === 'contrast') { lowPct = 0.03; highPct = 0.95; gamma = 1.0; sharpAmt = 0.35; }
    else if (mode === 'anti-glare') { lowPct = 0.05; highPct = 0.98; gamma = 1.45; sharpAmt = 0.2; }
    else if (mode === 'shadow-lift') { lowPct = 0.02; highPct = 0.94; gamma = 0.68; sharpAmt = 0.25; }

    applyLuminanceContrastStretch(d, grays, w, h, lowPct, highPct, gamma);

    if (sharpAmt > 0) {
      const copy = new Uint8ClampedArray(d);
      const stride = w * 4;
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const idx = (y * w + x) * 4;
          for (let c = 0; c < 3; c++) {
            const center = copy[idx + c];
            const blur = (
              copy[idx - stride + c] + copy[idx + stride + c] +
              copy[idx - 4 + c] + copy[idx + 4 + c] + center * 4
            ) * 0.125;
            const v = center + (center - blur) * sharpAmt;
            d[idx + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
          }
        }
      }
    }

    ctx.putImageData(imgData, 0, 0);
    return canvas;
  }

  function estimatePlateGeometry(sourceCanvas, box) {
    if (!box || box.width < 20 || box.height < 10) {
      return { angleDeg: 0, strength: 0, rotL: box ? box.width : 0, rotH: box ? box.height : 0, cxOffset: 0, cyOffset: 0 };
    }
    // Geometric tilt skip: very wide horizontal boxes cannot be tilted >5°
    if (box.width / Math.max(1, box.height) >= 3.3) {
      return { angleDeg: 0, strength: 0, rotL: box.width, rotH: box.height, cxOffset: 0, cyOffset: 0 };
    }
    const srcW = sourceCanvas.width;
    const srcH = sourceCanvas.height;
    const padX = box.width * 0.125;
    const padY = box.height * 0.125;
    const sx = Math.max(0, Math.floor(box.x - padX));
    const sy = Math.max(0, Math.floor(box.y - padY));
    const sw = Math.min(srcW - sx, Math.ceil(box.width + padX * 2));
    const sh = Math.min(srcH - sy, Math.ceil(box.height + padY * 2));
    if (sw < 16 || sh < 12) {
      return { angleDeg: 0, strength: 0, rotL: box.width, rotH: box.height, cxOffset: 0, cyOffset: 0 };
    }

    const aw = 120;
    const ah = Math.max(30, Math.round((sh / sw) * aw));
    const invScale = sw / aw;
    const c = document.createElement('canvas');
    c.width = aw;
    c.height = ah;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(sourceCanvas, sx, sy, sw, sh, 0, 0, aw, ah);
    const d = ctx.getImageData(0, 0, aw, ah).data;
    const g = new Float32Array(aw * ah);
    const hist = new Uint32Array(256);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      g[p] = l;
      hist[Math.min(255, Math.max(0, Math.round(l)))]++;
    }

    // 1) Expanded ±55° Sobel edge orientation histogram (111 bins)
    const bins = new Float32Array(111);
    let totalWeight = 0;
    const radToDeg = 180 / Math.PI;
    for (let y = 1; y < ah - 1; y++) {
      for (let x = 1; x < aw - 1; x++) {
        const idx = y * aw + x;
        const gx = -g[idx - aw - 1] + g[idx - aw + 1] - 2 * g[idx - 1] + 2 * g[idx + 1] - g[idx + aw - 1] + g[idx + aw + 1];
        const gy = -g[idx - aw - 1] - 2 * g[idx - aw] - g[idx - aw + 1] + g[idx + aw - 1] + 2 * g[idx + aw] + g[idx + aw + 1];
        const agx = Math.abs(gx);
        const agy = Math.abs(gy);
        const mag = agx + agy;
        // Relaxed filter passes borders tilted up to ~61°
        if (mag < 80 || agy < agx * 0.55) continue;
        let angle = Math.atan2(-gx, gy) * radToDeg;
        if (angle > 90) angle -= 180;
        if (angle < -90) angle += 180;
        if (angle < -55 || angle > 55) continue;
        const bin = Math.round(angle + 55);
        if (bin >= 0 && bin <= 110) {
          bins[bin] += mag;
          totalWeight += mag;
        }
      }
    }
    let sobelAngle = 0;
    let sobelStrength = 0;
    if (totalWeight > 0) {
      let bestBin = 55;
      let bestVal = -1;
      for (let i = 1; i < 110; i++) {
        const val = bins[i - 1] * 0.25 + bins[i] * 0.5 + bins[i + 1] * 0.25;
        if (val > bestVal) {
          bestVal = val;
          bestBin = i;
        }
      }
      sobelStrength = bestVal / totalWeight;
      sobelAngle = bestBin - 55;
    }

    // 2) Bright-Pixel PCA inside inner YOLO box (recovers exact steep diagonal angle & true plate W/H)
    const target70 = aw * ah * 0.70;
    let cum = 0;
    let thr70 = 150;
    for (let v = 0; v < 256; v++) {
      cum += hist[v];
      if (cum >= target70) { thr70 = v; break; }
    }
    const ix0 = Math.max(1, Math.floor((box.x - sx) / invScale));
    const iy0 = Math.max(1, Math.floor((box.y - sy) / invScale));
    const ix1 = Math.min(aw - 1, Math.ceil((box.x + box.width - sx) / invScale));
    const iy1 = Math.min(ah - 1, Math.ceil((box.y + box.height - sy) / invScale));
    let sumX = 0, sumY = 0, sumW = 0;
    for (let y = iy0; y < iy1; y++) {
      const row = y * aw;
      for (let x = ix0; x < ix1; x++) {
        const l = g[row + x];
        if (l >= thr70) {
          sumX += x;
          sumY += y;
          sumW += 1;
        }
      }
    }

    let angleDeg = 0;
    let rotL = box.width;
    let rotH = box.height;
    let elongation = 0;
    if (sumW >= 24) {
      const mx = sumX / sumW;
      const my = sumY / sumW;
      let mu20 = 0, mu02 = 0, mu11 = 0;
      for (let y = iy0; y < iy1; y++) {
        const row = y * aw;
        for (let x = ix0; x < ix1; x++) {
          if (g[row + x] >= thr70) {
            const dx = x - mx;
            const dy = y - my;
            mu20 += dx * dx;
            mu02 += dy * dy;
            mu11 += dx * dy;
          }
        }
      }
      mu20 /= sumW;
      mu02 /= sumW;
      mu11 /= sumW;

      let pcaAngle = 0.5 * Math.atan2(2 * mu11, mu20 - mu02) * radToDeg;
      if (pcaAngle > 90) pcaAngle -= 180;
      if (pcaAngle < -90) pcaAngle += 180;

      const t = 0.5 * (mu20 + mu02);
      const dd = Math.hypot(0.5 * (mu20 - mu02), mu11);
      const lam1 = Math.max(1, t + dd);
      const lam2 = Math.max(1, t - dd);
      elongation = Math.sqrt(lam1 / lam2);

      const diag = Math.hypot(box.width, box.height);
      if (elongation >= 2.0 && Math.abs(pcaAngle) <= 55) {
        rotL = Math.max(0.72 * diag, Math.min(1.05 * diag, 3.55 * Math.sqrt(lam1) * invScale));
        rotH = Math.max(0.20 * rotL, Math.min(box.height, Math.min(0.30 * rotL, 3.30 * Math.sqrt(lam2) * invScale)));
        if (Math.abs(pcaAngle) >= 8) {
          if (sobelStrength >= 0.065 && Math.abs(sobelAngle - pcaAngle) <= 10) {
            angleDeg = Math.round((pcaAngle + sobelAngle) * 0.5);
          } else {
            angleDeg = Math.round(pcaAngle);
          }
        }
      }
    }

    if (angleDeg === 0 && sobelStrength >= 0.065 && Math.abs(sobelAngle) >= 4) {
      angleDeg = Math.round(sobelAngle);
      const diag = Math.hypot(box.width, box.height);
      rotL = Math.max(box.width, 0.88 * diag);
      rotH = Math.min(box.height, 0.25 * rotL);
    }

    if (Math.abs(angleDeg) >= 12) {
      const diag = Math.hypot(box.width, box.height);
      rotL = Math.max(0.82 * diag, Math.min(1.08 * diag, rotL));
      rotH = Math.max(0.20 * rotL, Math.min(0.34 * rotL, rotH));
    }

    return {
      angleDeg,
      strength: Math.max(sobelStrength, elongation >= 2.0 ? 0.25 : 0),
      rotL,
      rotH,
      cxOffset: 0,
      cyOffset: 0
    };
  }

  function estimatePlateTiltAngle(sourceCanvas, box) {
    return estimatePlateGeometry(sourceCanvas, box);
  }

  function renderPlateCropCanvas(sourceCanvas, box, opts, reuseCanvas) {
    const o = opts || {};
    const outW = o.outW || OCR_W;
    const outH = o.outH || OCR_H;
    const srcW = sourceCanvas.width;
    const srcH = sourceCanvas.height;
    const angleDeg = o.angleDeg || 0;
    const mode = o.mode || 'raw';

    const target = reuseCanvas || document.createElement('canvas');
    if (target.width !== outW) target.width = outW;
    if (target.height !== outH) target.height = outH;
    const tctx = target.getContext('2d', { willReadFrequently: true });
    tctx.fillStyle = '#000';
    tctx.fillRect(0, 0, outW, outH);
    tctx.imageSmoothingEnabled = true;
    tctx.imageSmoothingQuality = 'high';

    if (!box) {
      tctx.drawImage(sourceCanvas, 0, 0, srcW, srcH, 0, 0, outW, outH);
      return applyLightingMode(target, mode);
    }

    const padLeft = typeof o.padLeft === 'number' ? o.padLeft : (typeof o.padX === 'number' ? o.padX : 0.06);
    const padRight = typeof o.padRight === 'number' ? o.padRight : (typeof o.padX === 'number' ? o.padX : 0.06);
    const padY = typeof o.padY === 'number' ? o.padY : 0.08;

    if (Math.abs(angleDeg) < 0.5) {
      const sx = Math.max(0, box.x - box.width * padLeft);
      const sy = Math.max(0, box.y - box.height * padY);
      const ex = Math.min(srcW, box.x + box.width * (1 + padRight));
      const ey = Math.min(srcH, box.y + box.height * (1 + padY));
      const sw = Math.max(8, ex - sx);
      const sh = Math.max(8, ey - sy);
      tctx.drawImage(sourceCanvas, sx, sy, sw, sh, 0, 0, outW, outH);
    } else {
      // Use true rotated plate extents (NOT square AABB!) so diagonal plates fill 128x64 cleanly
      const diag = Math.hypot(box.width, box.height);
      const radA = Math.abs(angleDeg) * Math.PI / 180;
      const baseL = (typeof o.rotL === 'number' && o.rotL > 10) ? o.rotL : Math.max(box.width, 0.88 * diag);
      const baseH = (typeof o.rotH === 'number' && o.rotH > 6)
        ? o.rotH
        : Math.min(box.height, Math.max(0.24 * baseL, box.height * Math.cos(radA) * 0.72));
      const cropW = baseL * (1 + padLeft + padRight);
      const cropH = baseH * (1 + padY * 2);
      const cx = box.x + box.width * 0.5 + baseL * (padRight - padLeft) * 0.5;
      const cy = box.y + box.height * 0.5;
      const rad = (-angleDeg * Math.PI) / 180;
      tctx.save();
      tctx.translate(outW * 0.5, outH * 0.5);
      tctx.scale(outW / Math.max(8, cropW), outH / Math.max(8, cropH));
      tctx.rotate(rad);
      tctx.translate(-cx, -cy);
      tctx.drawImage(sourceCanvas, 0, 0);
      tctx.restore();
    }

    return applyLightingMode(target, mode);
  }

  /* ==========================================================================
     Cache API Streaming Downloader
     ========================================================================== */
  async function fetchCachedBuffer(url, label, onProgress) {
    let cache = null;
    if (typeof global.caches !== 'undefined') {
      try {
        cache = await global.caches.open(MODEL_CACHE_NAME);
        const hit = await cache.match(url);
        if (hit && hit.ok) {
          const buf = await hit.arrayBuffer();
          if (buf.byteLength > 100000) {
            if (typeof onProgress === 'function') onProgress(`${label} (önbellekten)`, 100);
            return buf;
          }
        }
      } catch (e) {}
    }

    if (typeof onProgress === 'function') onProgress(`${label} indiriliyor...`, 2);
    const resp = await fetch(url, { mode: 'cors' });
    if (!resp.ok) throw new Error(`${label} indirilemedi (HTTP ${resp.status})`);

    const totalBytes = parseInt(resp.headers.get('content-length') || '0', 10);
    let buffer;
    if (resp.body && typeof resp.body.getReader === 'function') {
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      let lastPct = -1;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          chunks.push(value);
          received += value.byteLength;
          if (typeof onProgress === 'function' && totalBytes > 0) {
            const pct = Math.min(100, Math.floor((received / totalBytes) * 100));
            if (pct !== lastPct && (pct % 4 === 0 || pct === 100)) {
              lastPct = pct;
              onProgress(`${label} indiriliyor... %${pct}`, pct);
            }
          }
        }
      }
      const merged = new Uint8Array(received);
      let off = 0;
      for (let i = 0; i < chunks.length; i++) {
        merged.set(chunks[i], off);
        off += chunks[i].byteLength;
      }
      buffer = merged.buffer;
    } else {
      buffer = await resp.arrayBuffer();
    }

    if (buffer.byteLength < 100000) {
      throw new Error(`${label} dosyası bozuk veya eksik.`);
    }

    if (cache) {
      try {
        await cache.put(url, new Response(buffer.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream' }
        }));
      } catch (e) {}
    }
    return buffer;
  }

  /* ==========================================================================
     Geometry Helpers
     ========================================================================== */
  function computeIoU(a, b) {
    const ix1 = Math.max(a.x, b.x);
    const iy1 = Math.max(a.y, b.y);
    const ix2 = Math.min(a.x + a.width, b.x + b.width);
    const iy2 = Math.min(a.y + a.height, b.y + b.height);
    const iw = Math.max(0, ix2 - ix1);
    const ih = Math.max(0, iy2 - iy1);
    const inter = iw * ih;
    if (inter <= 0) return 0;
    const union = a.width * a.height + b.width * b.height - inter;
    return union > 0 ? inter / union : 0;
  }

  function applyNMS(boxes, iouThreshold) {
    const sorted = boxes.slice().sort((a, b) => b.score - a.score);
    const kept = [];
    for (let i = 0; i < sorted.length; i++) {
      const cand = sorted[i];
      let suppressed = false;
      for (let j = 0; j < kept.length; j++) {
        if (computeIoU(cand, kept[j]) >= iouThreshold) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) kept.push(cand);
    }
    return kept;
  }

  /* ==========================================================================
     Main Engine Controller
     ========================================================================== */
  const Engine = {
    engineMode: 'none', // 'none' | 'onnx' | 'tesseract'
    detSession: null,
    ocrSession: null,
    detSize: 512,
    detSourceUrl: '',
    ocrSourceUrl: '',
    initPromise: null,
    tesseractWorker: null,
    tesseractPromise: null,
    detCanvas: null,
    ocrCanvas: null,
    _detInputBuf: null,
    _ocrRgbBuf: null,

    PLATE_REGIONS,
    REGION_TO_COUNTRY_LABEL,
    countryLabelFor,
    formatForeignPlate,
    detectLeftBlueStrip,
    analyzeSceneLighting,
    estimatePlateGeometry,
    decodePlateUniversalFromProbs,
    estimatePlateTiltAngle,
    loadImageSource,
    downscaleToCanvas,

    async getCacheStatus() {
      if (typeof global.caches === 'undefined') {
        return { supported: false, cachedCount: 0, totalBytes: 0, ready: false };
      }
      try {
        const cache = await global.caches.open(MODEL_CACHE_NAME);
        const keys = await cache.keys();
        let totalBytes = 0;
        let hasDet = false;
        let hasOcr = false;
        for (let i = 0; i < keys.length; i++) {
          const url = keys[i].url;
          if (DETECTOR_SOURCES.some(s => url.endsWith(s.url.replace('./', '/')) || url === s.url)) hasDet = true;
          if (OCR_SOURCES.some(s => url.endsWith(s.url.replace('./', '/')) || url === s.url)) hasOcr = true;
          const resp = await cache.match(keys[i]);
          if (resp) {
            const buf = await resp.arrayBuffer();
            totalBytes += buf.byteLength;
          }
        }
        return {
          supported: true,
          cachedCount: keys.length,
          totalBytes,
          ready: hasDet && hasOcr,
          hasDet,
          hasOcr
        };
      } catch (e) {
        return { supported: true, cachedCount: 0, totalBytes: 0, ready: false };
      }
    },

    async clearModelCache() {
      this.detSession = null;
      this.ocrSession = null;
      this.initPromise = null;
      this.engineMode = 'none';
      if (typeof global.caches !== 'undefined') {
        const keys = await global.caches.keys();
        for (let i = 0; i < keys.length; i++) {
          if (keys[i].startsWith('kmo-alpr-models')) {
            await global.caches.delete(keys[i]);
          }
        }
      }
      return true;
    },

    async init(onProgress) {
      if (this.detSession && this.ocrSession) {
        this.engineMode = 'onnx';
        return true;
      }
      if (this.initPromise) return this.initPromise;

      this.initPromise = (async () => {
        if (typeof global.ort === 'undefined' || !global.ort.InferenceSession) {
          throw new Error('onnxruntime-web yüklenemedi.');
        }

        // Single-threaded SIMD WASM (works on GitHub Pages without COOP/COEP headers)
        if (global.ort.env && global.ort.env.wasm) {
          global.ort.env.wasm.numThreads = 1;
          global.ort.env.wasm.simd = true;
          global.ort.env.wasm.wasmPaths = ORT_WASM_PATH;
        }

        let detBuf = null;
        let detSrc = null;
        let lastErr = null;
        for (let i = 0; i < DETECTOR_SOURCES.length; i++) {
          const src = DETECTOR_SOURCES[i];
          try {
            detBuf = await fetchCachedBuffer(src.url, src.label, (msg, pct) => {
              if (typeof onProgress === 'function') onProgress(msg, Math.round((pct || 0) * 0.55));
            });
            detSrc = src;
            break;
          } catch (e) {
            lastErr = e;
            console.warn('Detector source failed:', src.url, e);
          }
        }
        if (!detBuf || !detSrc) throw lastErr || new Error('Plaka tespit modeli yüklenemedi.');

        let ocrBuf = null;
        let ocrSrc = null;
        for (let i = 0; i < OCR_SOURCES.length; i++) {
          const src = OCR_SOURCES[i];
          try {
            ocrBuf = await fetchCachedBuffer(src.url, src.label, (msg, pct) => {
              if (typeof onProgress === 'function') onProgress(msg, 55 + Math.round((pct || 0) * 0.40));
            });
            ocrSrc = src;
            break;
          } catch (e) {
            lastErr = e;
            console.warn('OCR source failed:', src.url, e);
          }
        }
        if (!ocrBuf || !ocrSrc) throw lastErr || new Error('Plaka okuma modeli yüklenemedi.');

        if (typeof onProgress === 'function') onProgress('Yerel ONNX motoru başlatılıyor...', 96);
        const sessOpts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
        const [detSess, ocrSess] = await Promise.all([
          global.ort.InferenceSession.create(detBuf, sessOpts),
          global.ort.InferenceSession.create(ocrBuf, sessOpts)
        ]);

        this.detSession = detSess;
        this.ocrSession = ocrSess;
        this.detSize = detSrc.detSize;
        this.detSourceUrl = detSrc.url;
        this.ocrSourceUrl = ocrSrc.url;
        this.engineMode = 'onnx';
        if (typeof onProgress === 'function') onProgress('Yerel motor hazır (çevrimdışı kullanılabilir)', 100);
        return true;
      })().catch((err) => {
        console.warn('ONNX init failed, will use Tesseract fallback:', err);
        this.initPromise = null;
        this.detSession = null;
        this.ocrSession = null;
        this.engineMode = 'tesseract';
        return false;
      });

      return this.initPromise;
    },

    async preloadModels(onProgress) {
      return await this.init(onProgress);
    },

    async detectPlatesOnnx(sourceCanvas, scoreThr) {
      if (!this.detSession || typeof global.ort === 'undefined') return [];
      const thr = typeof scoreThr === 'number' ? scoreThr : 0.22;
      const srcW = sourceCanvas.width;
      const srcH = sourceCanvas.height;
      const S = this.detSize || 640;
      if (srcW < 8 || srcH < 8) return [];

      const scale = Math.min(S / srcW, S / srcH);
      const nw = Math.max(1, Math.round(srcW * scale));
      const nh = Math.max(1, Math.round(srcH * scale));
      const padX = Math.floor((S - nw) / 2);
      const padY = Math.floor((S - nh) / 2);

      if (!this.detCanvas || this.detCanvas.width !== S) {
        this.detCanvas = document.createElement('canvas');
        this.detCanvas.width = S;
        this.detCanvas.height = S;
      }
      const dctx = this.detCanvas.getContext('2d', { willReadFrequently: true });
      dctx.fillStyle = 'rgb(114, 114, 114)';
      dctx.fillRect(0, 0, S, S);
      dctx.imageSmoothingEnabled = true;
      dctx.imageSmoothingQuality = 'high';
      dctx.drawImage(sourceCanvas, 0, 0, srcW, srcH, padX, padY, nw, nh);

      const rgba = dctx.getImageData(0, 0, S, S).data;
      const planeSize = S * S;
      const needed = 3 * planeSize;
      if (!this._detInputBuf || this._detInputBuf.length !== needed) {
        this._detInputBuf = new Float32Array(needed);
      }
      const inputData = this._detInputBuf;
      const inv255 = 1.0 / 255.0;
      for (let i = 0, p = 0; i < rgba.length; i += 4, p++) {
        inputData[p] = rgba[i] * inv255;
        inputData[planeSize + p] = rgba[i + 1] * inv255;
        inputData[2 * planeSize + p] = rgba[i + 2] * inv255;
      }

      const inputName = (this.detSession.inputNames && this.detSession.inputNames[0]) || 'images';
      const outputName = (this.detSession.outputNames && this.detSession.outputNames[0]) || 'output0';
      const tensor = new global.ort.Tensor('float32', inputData, [1, 3, S, S]);
      const feeds = {};
      feeds[inputName] = tensor;
      const results = await this.detSession.run(feeds);
      const outTensor = results[outputName] || results[Object.keys(results)[0]];
      if (!outTensor || !outTensor.data) return [];

      const out = outTensor.data;
      const dims = outTensor.dims || [];
      let rowLen = 7;
      let numRows = 0;
      if (dims.length === 2) {
        numRows = dims[0];
        rowLen = dims[1];
      } else if (dims.length === 3) {
        numRows = dims[1];
        rowLen = dims[2];
      } else {
        numRows = Math.floor(out.length / 7);
      }

      const boxes = [];
      for (let i = 0; i < numRows; i++) {
        const base = i * rowLen;
        if (rowLen < 6) break;
        let x1, y1, x2, y2, score;
        if (rowLen >= 7) {
          x1 = out[base + 1]; y1 = out[base + 2]; x2 = out[base + 3]; y2 = out[base + 4]; score = out[base + 6];
        } else {
          x1 = out[base]; y1 = out[base + 1]; x2 = out[base + 2]; y2 = out[base + 3]; score = out[base + 4];
        }
        if (score < thr) continue;
        if (x2 <= 1.5 && y2 <= 1.5 && x1 <= 1.5 && y1 <= 1.5) {
          x1 *= S; y1 *= S; x2 *= S; y2 *= S;
        }
        const ox1 = Math.max(0, (x1 - padX) / scale);
        const oy1 = Math.max(0, (y1 - padY) / scale);
        const ox2 = Math.min(srcW, (x2 - padX) / scale);
        const oy2 = Math.min(srcH, (y2 - padY) / scale);
        const bw = ox2 - ox1;
        const bh = oy2 - oy1;
        if (bw < 14 || bh < 6) continue;
        boxes.push({ x: ox1, y: oy1, width: bw, height: bh, score });
      }
      return applyNMS(boxes, 0.45);
    },

    async detectPlatesMultiScaleOnnx(sourceCanvas, opts, onProgress) {
      const o = opts || {};
      const w = sourceCanvas.width;
      const h = sourceCanvas.height;
      const forceFullGrid = Boolean(o.forceFullGrid);
      const thr = typeof o.scoreThreshold === 'number' ? o.scoreThreshold : 0.20;

      if (typeof onProgress === 'function') onProgress('Tam kare taranıyor...');
      const allBoxes = await this.detectPlatesOnnx(sourceCanvas, thr);
      let tileCount = 1;

      const runTiles = async (tiles, label) => {
        for (let t = 0; t < tiles.length; t++) {
          const tl = tiles[t];
          if (tl.width < 60 || tl.height < 60) continue;
          if (typeof onProgress === 'function') {
            onProgress(`${label} (${t + 1}/${tiles.length})...`);
          }
          const tileCanvas = document.createElement('canvas');
          tileCanvas.width = tl.width;
          tileCanvas.height = tl.height;
          tileCanvas.getContext('2d').drawImage(sourceCanvas, tl.x, tl.y, tl.width, tl.height, 0, 0, tl.width, tl.height);
          const tb = await this.detectPlatesOnnx(tileCanvas, Math.max(0.18, thr - 0.02));
          tileCount++;
          for (let j = 0; j < tb.length; j++) {
            const zb = tb[j];
            allBoxes.push({
              x: zb.x + tl.x,
              y: zb.y + tl.y,
              width: zb.width,
              height: zb.height,
              score: zb.score * 0.98
            });
          }
        }
      };

      if (forceFullGrid && Math.max(w, h) >= 850) {
        const tw = Math.floor(w * 0.58);
        const th = Math.floor(h * 0.58);
        await runTiles([
          { x: 0, y: 0, width: tw, height: th },
          { x: w - tw, y: 0, width: tw, height: th },
          { x: 0, y: h - th, width: tw, height: th },
          { x: w - tw, y: h - th, width: tw, height: th },
          { x: Math.floor(w * 0.20), y: Math.floor(h * 0.20), width: Math.floor(w * 0.60), height: Math.floor(h * 0.60) }
        ], 'Çoklu araç ızgara taraması');
      } else if (Math.max(w, h) >= 850) {
        // Smart adaptive mode: skip extra tiles if full-frame already got a crisp plate
        const maxScore = allBoxes.length > 0 ? allBoxes[0].score : 0;
        const maxW = allBoxes.reduce((m, b) => Math.max(m, b.width), 0);
        const solidHit = allBoxes.length > 0 && maxScore >= 0.40 && maxW >= w * 0.085;
        if (!solidHit) {
          await runTiles([
            { x: 0, y: Math.floor(h * 0.22), width: Math.floor(w * 0.60), height: Math.floor(h * 0.72) },
            { x: w - Math.floor(w * 0.60), y: Math.floor(h * 0.22), width: Math.floor(w * 0.60), height: Math.floor(h * 0.72) }
          ], 'Uzak plaka taraması');
          if (allBoxes.length === 0) {
            await runTiles([
              { x: Math.floor(w * 0.18), y: Math.floor(h * 0.04), width: Math.floor(w * 0.64), height: Math.floor(h * 0.58) }
            ], 'Üst merkez taraması');
          }
        }
      }

      const merged = applyNMS(allBoxes, 0.42).slice(0, 8);
      const lighting = analyzeSceneLighting(sourceCanvas);
      let nightRecoveryUsed = false;

      // Night/glare detector recovery: ONLY runs when normal pass got 0 plates or very weak score
      const bestScore = merged.length > 0 ? merged[0].score : 0;
      if ((merged.length === 0 || bestScore < 0.35) && lighting.isNightOrHighContrast) {
        if (typeof onProgress === 'function') onProgress('Gece/parlama kurtarma taraması...');
        const nightCanvas = buildNightRecoveryCanvas(sourceCanvas);
        const nb = await this.detectPlatesOnnx(nightCanvas, 0.16);
        tileCount++;
        if (nb.length > 0) {
          nightRecoveryUsed = true;
          const sx = w / nightCanvas.width;
          const sy = h / nightCanvas.height;
          for (let j = 0; j < nb.length; j++) {
            const b = nb[j];
            allBoxes.push({
              x: b.x * sx,
              y: b.y * sy,
              width: b.width * sx,
              height: b.height * sy,
              score: b.score * 0.96
            });
          }
        }
      }

      const finalBoxes = nightRecoveryUsed ? applyNMS(allBoxes, 0.42).slice(0, 8) : merged;
      return {
        boxes: finalBoxes,
        tileCount,
        lighting: { ...lighting, nightRecoveryUsed }
      };
    },

    async readSingleCropOnnx(sourceCanvas, box, cropOpts, decodeOpts) {
      if (!this.ocrSession || typeof global.ort === 'undefined') return null;
      if (!this.ocrCanvas) {
        this.ocrCanvas = document.createElement('canvas');
        this.ocrCanvas.width = OCR_W;
        this.ocrCanvas.height = OCR_H;
      }
      // First render raw crop to detect true left blue TR/EU strip before any lighting transform
      const mode = cropOpts.mode || 'raw';
      const c = renderPlateCropCanvas(sourceCanvas, box, {
        outW: OCR_W,
        outH: OCR_H,
        padX: cropOpts.padX,
        padY: cropOpts.padY,
        padLeft: cropOpts.padLeft,
        padRight: cropOpts.padRight,
        angleDeg: cropOpts.angleDeg || 0,
        rotL: cropOpts.rotL,
        rotH: cropOpts.rotH,
        mode: 'raw'
      }, this.ocrCanvas);
      // Single getImageData readback for raw mode (computes blue strip + glare ratio + feeds OCR buffer)
      const ocrCtx = c.getContext('2d', { willReadFrequently: true });
      const rawRgba = ocrCtx.getImageData(0, 0, OCR_W, OCR_H).data;
      const blueInfo = (decodeOpts && typeof decodeOpts.hasBlueStrip === 'boolean')
        ? { hasBlueStrip: decodeOpts.hasBlueStrip }
        : detectLeftBlueStripFromRgba(rawRgba, OCR_W, OCR_H);
      let blownPx = 0;
      for (let i = 0; i < rawRgba.length; i += 16) {
        const l = 0.299 * rawRgba[i] + 0.587 * rawRgba[i + 1] + 0.114 * rawRgba[i + 2];
        if (l > 235) blownPx++;
      }
      const cropBlownRatio = blownPx / Math.max(1, rawRgba.length / 16);
      let rgba = rawRgba;
      if (mode !== 'raw') {
        applyLightingMode(c, mode);
        rgba = ocrCtx.getImageData(0, 0, OCR_W, OCR_H).data;
      }
      const rgbLen = OCR_W * OCR_H * 3;
      if (!this._ocrRgbBuf || this._ocrRgbBuf.length !== rgbLen) {
        this._ocrRgbBuf = new Uint8Array(rgbLen);
      }
      const rgb = this._ocrRgbBuf;
      for (let i = 0, p = 0; i < rgba.length; i += 4, p += 3) {
        rgb[p] = rgba[i];
        rgb[p + 1] = rgba[i + 1];
        rgb[p + 2] = rgba[i + 2];
      }

      const inputName = (this.ocrSession.inputNames && this.ocrSession.inputNames[0]) || 'input';
      const tensor = new global.ort.Tensor('uint8', rgb, [1, OCR_H, OCR_W, 3]);
      const feeds = {};
      feeds[inputName] = tensor;
      const results = await this.ocrSession.run(feeds);

      let plateTensor = results.plate || null;
      let regionTensor = results.region || null;
      const keys = Object.keys(results);
      for (let i = 0; i < keys.length; i++) {
        const t = results[keys[i]];
        if (!t || !t.dims) continue;
        if (!plateTensor && t.dims.length === 3 && t.dims[1] === OCR_SLOTS) plateTensor = t;
        else if (!plateTensor && t.data && t.data.length === OCR_SLOTS * OCR_ALPHABET.length) plateTensor = t;
        if (!regionTensor && t.dims.length === 2 && t.dims[1] === PLATE_REGIONS.length) regionTensor = t;
        else if (!regionTensor && t.data && t.data.length === PLATE_REGIONS.length) regionTensor = t;
      }
      if (!plateTensor || !plateTensor.data) return null;

      const alphaLen = OCR_ALPHABET.length;
      const slotProbs = [];
      for (let s = 0; s < OCR_SLOTS; s++) {
        slotProbs.push(ensureSoftmaxProbs(plateTensor.data, s * alphaLen, alphaLen));
      }

      let regionName = 'Unknown';
      let regionProb = 0;
      let topRegions = [];
      if (regionTensor && regionTensor.data && regionTensor.data.length >= PLATE_REGIONS.length) {
        const regProbs = ensureSoftmaxProbs(regionTensor.data, 0, PLATE_REGIONS.length);
        topRegions = getTopRegions(regProbs, 3);
        if (topRegions.length > 0) {
          regionName = topRegions[0].region;
          regionProb = topRegions[0].prob;
        }
      }

      const decoded = decodePlateUniversalFromProbs(slotProbs, regionName, regionProb, topRegions, {
        ...(decodeOpts || {}),
        hasBlueStrip: blueInfo.hasBlueStrip
      });
      if (!decoded) return null;
      return {
        ...decoded,
        angleDeg: cropOpts.angleDeg || 0,
        cropBlownRatio,
        variantUsed: `${mode} pad=${(cropOpts.padX || 0).toFixed(2)} ang=${cropOpts.angleDeg || 0}°`,
        _cropOpts: cropOpts
      };
    },

    async readBoxMultiVariantOnnx(sourceCanvas, box, options) {
      const opts = options || {};
      const deepTta = opts.deepTta !== false;

      const geom = box ? estimatePlateGeometry(sourceCanvas, box) : { angleDeg: 0, strength: 0, rotL: 0, rotH: 0 };
      const estAngle = geom.angleDeg || 0;
      const baseAngle = Math.abs(estAngle) >= 6 ? estAngle : 0;
      const rotL = geom.rotL || undefined;
      const rotH = geom.rotH || undefined;

      const allReads = [];
      const evalList = async (list, earlyStop) => {
        for (let i = 0; i < list.length; i++) {
          const r = await this.readSingleCropOnnx(sourceCanvas, box, list[i], {});
          if (r) allReads.push(r);
          if (earlyStop && earlyStop()) break;
        }
      };

      const getCurrentBest = () => this.selectBestCompleteCandidate(allReads);
      let curBest = null;
      let fastExited = false;

      if (box) {
        const isSteep = Math.abs(baseAngle) >= 12;
        const p1PadY = isSteep ? 0.06 : 0.07;
        // Pass 1: tight crop keeps small/medium night digits large & crisp inside 128x64
        const r1 = await this.readSingleCropOnnx(
          sourceCanvas,
          box,
          { padX: 0.07, padY: p1PadY, angleDeg: baseAngle, rotL, rotH, mode: 'raw' },
          {}
        );
        if (r1) allReads.push(r1);
        curBest = getCurrentBest();

        // Edge-safe 1-pass fast exit: NEVER exits if edgeClear is false, edits > 0, or short plate
        const onePassSafe = Boolean(
          !isSteep &&
          r1 &&
          r1.ocrConf >= 0.94 &&
          r1.minSlotP >= 0.84 &&
          r1.edits === 0 &&
          r1.edgeClear === true &&
          (
            (!r1.isForeign && r1.compact.length >= 7) ||
            (r1.isForeign && r1.compact.length >= 6 && r1.regionProb >= 0.80)
          )
        );
        if (onePassSafe) {
          fastExited = true;
        } else {
          // Pass 2: always run inner-plate white-balanced sharpened crop at tight-medium pad
          const pass2List = [
            { padX: 0.10, padY: isSteep ? 0.05 : 0.07, angleDeg: baseAngle, rotL, rotH, mode: 'wb-sharp' }
          ];
          if (isSteep && rotL) {
            pass2List.push({ padX: 0.10, padY: 0.05, angleDeg: baseAngle, rotL, rotH: rotL * 0.22, mode: 'wb-sharp' });
            pass2List.push({ padX: 0.10, padY: 0.06, angleDeg: baseAngle, rotL, rotH: rotL * 0.34, mode: 'wb-sharp' });
          }
          if (!r1 || !r1.edgeClear) {
            pass2List.push({ padX: 0.18, padY: 0.10, angleDeg: baseAngle, rotL, rotH, mode: 'wb-sharp' });
          }
          await evalList(pass2List, null);
          curBest = getCurrentBest();
        }
      } else {
        await evalList([
          { padX: 0, padY: 0, angleDeg: 0, mode: 'raw' },
          { padX: 0, padY: 0, angleDeg: 0, mode: 'contrast' }
        ], null);
        curBest = getCurrentBest();
      }

      // Agreement early exit (when Pass 1 + Pass 2 agree cleanly)
      const phase1Agreed = fastExited || (
        allReads.length >= 2 &&
        allReads[0].compact === allReads[1].compact &&
        curBest &&
        curBest.ocrConf >= 0.88 &&
        curBest.minSlotP >= 0.78
      );

      // Phase 2: crisp tie-breaker crops FIRST (avoid shrinking plate horizontally when edges are already clear!)
      if (deepTta && box && !phase1Agreed) {
        const phase2 = [
          { padX: 0.06, padY: 0.06, angleDeg: baseAngle, rotL, rotH, mode: 'wb-sharp' },
          { padX: 0.08, padY: 0.07, angleDeg: baseAngle, rotL, rotH, mode: 'contrast' },
          { padX: 0.08, padY: 0.07, angleDeg: baseAngle, rotL, rotH, mode: 'retinex-glare' }
        ];
        if (!curBest || !curBest.edgeClear) {
          phase2.push({ padX: 0.20, padY: 0.11, angleDeg: baseAngle, rotL, rotH, mode: 'wb-sharp' });
        }
        if (baseAngle !== 0) {
          phase2.push({ padX: 0.08, padY: 0.07, angleDeg: 0, mode: 'wb-sharp' });
        }
        phase2.push({ padX: 0.09, padY: 0.08, angleDeg: baseAngle, rotL, rotH, mode: 'shadow-lift' });

        await evalList(phase2, () => {
          const b = getCurrentBest();
          return Boolean(b && b.count >= 2 && b.sharpCount >= 1 && b.ocrConf >= 0.90 && b.minSlotP >= 0.80);
        });
        curBest = getCurrentBest();
      }

      // Phase 3: angle sweep (including steep ±38° / ±46° for nearly-square diagonal boxes)
      if (deepTta && box && (!curBest || curBest.ocrConf < 0.78 || curBest.minSlotP < 0.62)) {
        const boxAspect = box.width / Math.max(1, box.height);
        const sweepAngles = boxAspect < 2.2 ? [-16, 16, -38, 38] : [-14, 14];
        const sweep1 = sweepAngles.filter(a => Math.abs(a - baseAngle) >= 5);
        await evalList(sweep1.map(a => ({ padX: 0.14, padY: 0.11, angleDeg: a, mode: 'wb-sharp' })), () => {
          const b = getCurrentBest();
          return Boolean(b && b.ocrConf >= 0.82 && b.minSlotP >= 0.65);
        });
        curBest = getCurrentBest();
        if (!curBest && boxAspect < 2.2) {
          const sweep2 = [-26, 26, -46, 46].filter(a => Math.abs(a - baseAngle) >= 5);
          await evalList(sweep2.map(a => ({ padX: 0.14, padY: 0.11, angleDeg: a, mode: 'contrast' })), () => {
            const b = getCurrentBest();
            return Boolean(b && b.ocrConf >= 0.80);
          });
          curBest = getCurrentBest();
        }
      }

      // Hallucination guard against illegible glare/smear blobs
      if (!curBest || curBest.ocrConf < 0.52 || (curBest.minSlotP < 0.30 && curBest.edits >= 2)) {
        return null;
      }

      // Render crisp 256x128 preview thumbnail of winning deskewed crop
      let cropDataUrl = '';
      try {
        const previewCanvas = renderPlateCropCanvas(sourceCanvas, box, {
          outW: 256,
          outH: 128,
          padX: curBest._cropOpts.padX,
          padY: curBest._cropOpts.padY,
          angleDeg: curBest._cropOpts.angleDeg || 0,
          rotL: curBest._cropOpts.rotL,
          rotH: curBest._cropOpts.rotH,
          mode: curBest._cropOpts.mode || 'raw'
        });
        cropDataUrl = previewCanvas.toDataURL('image/jpeg', 0.90);
      } catch (e) {}

      const clean = { ...curBest };
      delete clean._cropOpts;
      return {
        ...clean,
        detScore: box ? (box.score || 1) : clean.ocrConf,
        box: box || null,
        cropDataUrl,
        variantCount: allReads.length,
        estimatedTiltDeg: estAngle
      };
    },

    // Substring Dominance (Completeness Rule): prevents tight truncated reads from winning
    selectBestCompleteCandidate(reads) {
      if (!reads || reads.length === 0) return null;

      const byCompact = new Map();
      for (let i = 0; i < reads.length; i++) {
        const r = reads[i];
        const key = r.compact || compactPlate(r.plate);
        if (!key) continue;
        let entry = byCompact.get(key);
        if (!entry) {
          entry = { best: r, count: 0, sharpCount: 0, maxMinSlotP: 0, totalConf: 0, confirmedTr: false, sawBlueStrip: false };
          byCompact.set(key, entry);
        }
        entry.count++;
        entry.totalConf += r.ocrConf;
        if (r.minSlotP > entry.maxMinSlotP) entry.maxMinSlotP = r.minSlotP;
        const m = (r._cropOpts && r._cropOpts.mode) || 'raw';
        const px = (r._cropOpts && typeof r._cropOpts.padX === 'number') ? r._cropOpts.padX : 0;
        if ((m === 'wb-sharp' || m === 'contrast') && px <= 0.12) entry.sharpCount++;
        if (r.hasBlueStrip) entry.sawBlueStrip = true;
        if (r.isForeign === false && r.edits === 0) entry.confirmedTr = true;
        if (r.score > entry.best.score) entry.best = r;
      }

      const entries = Array.from(byCompact.values()).map(e => {
        const base = { ...e.best };
        if (e.confirmedTr && base.isForeign) {
          base.isForeign = false;
          base.region = 'Turkey';
          base.countryLabel = countryLabelFor('Turkey');
        }
        if (e.sawBlueStrip) base.hasBlueStrip = true;
        const modeName = (base._cropOpts && base._cropOpts.mode) || 'raw';
        const gentleBonus = ((modeName === 'raw' && e.maxMinSlotP >= 0.84) || modeName === 'wb-sharp' || modeName === 'contrast') ? 0.045 : 0;
        const sharpBonus = 0.06 * Math.min(2, e.sharpCount);
        const minSlotBonus = 0.10 * e.maxMinSlotP;
        return {
          ...base,
          count: e.count,
          sharpCount: e.sharpCount,
          rank: base.score + gentleBonus + sharpBonus + minSlotBonus + Math.min(0.22, (e.count - 1) * 0.08) + (base.exact ? 0.05 : 0)
        };
      });

      // Apply substring dominance: if B strictly contains A and is confident, boost B & penalize truncated A
      for (let i = 0; i < entries.length; i++) {
        const a = entries[i];
        for (let j = 0; j < entries.length; j++) {
          if (i === j) continue;
          const b = entries[j];
          if (
            b.compact.length > a.compact.length &&
            b.compact.includes(a.compact) &&
            b.minSlotP >= 0.58 &&
            b.ocrConf >= 0.68
          ) {
            b.rank += 0.35;
            a.rank -= 0.45;
          }
        }
      }

      entries.sort((a, b) => b.rank - a.rank);
      return entries[0];
    },

    async recognizeFromCanvas(sourceCanvas, options, onProgress) {
      const opts = options || {};
      const t0 = performance.now();
      const hasNeural = await this.init(onProgress);

      if (hasNeural) {
        const tDet0 = performance.now();
        const detRes = await this.detectPlatesMultiScaleOnnx(sourceCanvas, opts, onProgress);
        const detMs = Math.round(performance.now() - tDet0);

        const boxes = detRes.boxes || [];
        const tOcr0 = performance.now();
        const candidates = [];

        for (let i = 0; i < boxes.length; i++) {
          if (typeof onProgress === 'function') {
            onProgress(`Plaka okunuyor (${i + 1}/${boxes.length})...`, null);
          }
          const read = await this.readBoxMultiVariantOnnx(sourceCanvas, boxes[i], opts);
          if (read) {
            candidates.push({ ...read, index: i + 1 });
          }
        }

        // If detector found nothing or low-conf read, try ±38° rotated-frame recovery (steep diagonal accident photos)
        let bestSoFar = candidates.reduce((m, c) => Math.max(m, c.ocrConf || 0), 0);
        let rotatedRecoveryUsed = false;
        if (candidates.length === 0 || bestSoFar < 0.65) {
          const work = downscaleToCanvas(sourceCanvas, 1024);
          const sBack = sourceCanvas.width / work.width;
          const ww = work.width;
          const wh = work.height;
          const diag = Math.ceil(Math.hypot(ww, wh));
          const rotAngles = [-38, 38];

          for (let ri = 0; ri < rotAngles.length; ri++) {
            const rotDeg = rotAngles[ri];
            if (typeof onProgress === 'function') {
              onProgress(`Çapraz açı kurtarma taraması (${rotDeg > 0 ? '+' : ''}${rotDeg}°)...`, null);
            }
            const rotCanvas = document.createElement('canvas');
            rotCanvas.width = diag;
            rotCanvas.height = diag;
            const rctx = rotCanvas.getContext('2d');
            rctx.fillStyle = '#000';
            rctx.fillRect(0, 0, diag, diag);
            rctx.translate(diag * 0.5, diag * 0.5);
            rctx.rotate((rotDeg * Math.PI) / 180);
            rctx.drawImage(work, -ww * 0.5, -wh * 0.5);

            let rBoxes = await this.detectPlatesOnnx(rotCanvas, 0.17);
            if (rBoxes.length === 0 && detRes.lighting && detRes.lighting.isNightOrHighContrast) {
              const rNight = buildNightRecoveryCanvas(rotCanvas);
              const rnBoxes = await this.detectPlatesOnnx(rNight, 0.14);
              const rsx = diag / rNight.width;
              const rsy = diag / rNight.height;
              rBoxes = rnBoxes.map(b => ({
                x: b.x * rsx,
                y: b.y * rsy,
                width: b.width * rsx,
                height: b.height * rsy,
                score: b.score * 0.96
              }));
            }

            const invRad = (-rotDeg * Math.PI) / 180;
            const cosI = Math.cos(invRad);
            const sinI = Math.sin(invRad);
            const mapPointBack = (px, py) => {
              const dx = px - diag * 0.5;
              const dy = py - diag * 0.5;
              const ox = (dx * cosI - dy * sinI + ww * 0.5) * sBack;
              const oy = (dx * sinI + dy * cosI + wh * 0.5) * sBack;
              return { x: ox, y: oy };
            };

            let gotGood = false;
            for (let bi = 0; bi < Math.min(3, rBoxes.length); bi++) {
              const rb = rBoxes[bi];
              const read = await this.readBoxMultiVariantOnnx(rotCanvas, rb, opts);
              if (!read) continue;
              const quad = [
                mapPointBack(rb.x, rb.y),
                mapPointBack(rb.x + rb.width, rb.y),
                mapPointBack(rb.x + rb.width, rb.y + rb.height),
                mapPointBack(rb.x, rb.y + rb.height)
              ];
              const minX = Math.max(0, Math.min(...quad.map(p => p.x)));
              const minY = Math.max(0, Math.min(...quad.map(p => p.y)));
              const maxX = Math.min(sourceCanvas.width, Math.max(...quad.map(p => p.x)));
              const maxY = Math.min(sourceCanvas.height, Math.max(...quad.map(p => p.y)));
              const mappedBox = { x: minX, y: minY, width: Math.max(8, maxX - minX), height: Math.max(8, maxY - minY), score: rb.score };
              rotatedRecoveryUsed = true;
              candidates.push({
                ...read,
                box: mappedBox,
                quad,
                rotatedFrameDeg: rotDeg,
                estimatedTiltDeg: -rotDeg,
                index: candidates.length + 1
              });
              boxes.push(mappedBox);
              if (read.ocrConf >= 0.72) gotGood = true;
            }
            if (gotGood) break;
          }
        }

        // Only try full-frame direct CCT when photo itself is already plate-shaped (aspect >= 1.8)
        if (candidates.length === 0 && (sourceCanvas.width / Math.max(1, sourceCanvas.height)) >= 1.8) {
          if (typeof onProgress === 'function') onProgress('Yakın çekim doğrudan okunuyor...', null);
          const fullBox = { x: 0, y: 0, width: sourceCanvas.width, height: sourceCanvas.height, score: 1 };
          const fullRead = await this.readBoxMultiVariantOnnx(sourceCanvas, null, opts);
          if (fullRead && fullRead.ocrConf >= 0.62) {
            candidates.push({ ...fullRead, box: fullBox, index: 1 });
          }
        }

        const ocrMs = Math.round(performance.now() - tOcr0);
        const totalMs = Math.round(performance.now() - t0);

        // Deduplicate by compact plate keeping highest quality read
        const uniqueMap = new Map();
        for (let i = 0; i < candidates.length; i++) {
          const c = candidates[i];
          const prev = uniqueMap.get(c.compact);
          if (!prev || c.ocrConf > prev.ocrConf) {
            uniqueMap.set(c.compact, c);
          }
        }
        const unique = Array.from(uniqueMap.values()).sort((a, b) => (b.ocrConf * 0.65 + b.detScore * 0.35) - (a.ocrConf * 0.65 + a.detScore * 0.35));

        return {
          engine: 'onnx',
          detSize: this.detSize,
          candidates: unique,
          allDetections: boxes,
          lighting: { ...(detRes.lighting || {}), rotatedRecoveryUsed },
          timing: { detMs, ocrMs, totalMs, tileCount: detRes.tileCount }
        };
      }

      // Tesseract fallback (supports both TR & foreign plates)
      const fallback = await this.recognizeWithTesseract(sourceCanvas, opts, onProgress);
      const totalMs = Math.round(performance.now() - t0);
      return {
        engine: 'tesseract',
        detSize: 0,
        candidates: fallback ? [fallback] : [],
        allDetections: [],
        timing: { detMs: 0, ocrMs: totalMs, totalMs, tileCount: 1 }
      };
    },

    async recognizeManualCrop(sourceCanvas, rect, options, onProgress) {
      const opts = options || {};
      const t0 = performance.now();
      const hasNeural = await this.init(onProgress);
      if (!hasNeural) {
        return await this.recognizeFromCanvas(renderPlateCropCanvas(sourceCanvas, rect, {
          outW: Math.max(240, Math.round(rect.width)),
          outH: Math.max(80, Math.round(rect.height)),
          padX: 0.08, padY: 0.08, mode: 'contrast'
        }), opts, onProgress);
      }

      if (typeof onProgress === 'function') onProgress('İşaretlenen bölge analiz ediliyor...', null);
      const read = await this.readBoxMultiVariantOnnx(sourceCanvas, {
        x: rect.x, y: rect.y, width: rect.width, height: rect.height, score: 1
      }, { ...opts, deepTta: true });
      const totalMs = Math.round(performance.now() - t0);
      return {
        engine: 'onnx',
        detSize: this.detSize,
        candidates: read ? [{ ...read, index: 1 }] : [],
        allDetections: [rect],
        timing: { detMs: 0, ocrMs: totalMs, totalMs, tileCount: 1 }
      };
    },

    async getTesseractWorker() {
      if (this.tesseractWorker) return this.tesseractWorker;
      if (this.tesseractPromise) return this.tesseractPromise;
      if (typeof global.Tesseract === 'undefined') {
        throw new Error('Yedek Tesseract kütüphanesi yüklenemedi.');
      }
      this.tesseractPromise = (async () => {
        const w = await global.Tesseract.createWorker('eng');
        await w.setParameters({
          tessedit_char_whitelist: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',
          preserve_interword_spaces: '1',
          tessedit_pageseg_mode: '6'
        });
        this.tesseractWorker = w;
        return w;
      })().catch((e) => {
        this.tesseractPromise = null;
        throw e;
      });
      return this.tesseractPromise;
    },

    async recognizeWithTesseract(sourceCanvas, opts, onProgress) {
      try {
        if (typeof onProgress === 'function') onProgress('Yedek OCR (Tesseract) çalıştırılıyor...', null);
        const w = await this.getTesseractWorker();
        const scaled = downscaleToCanvas(sourceCanvas, 1200);
        applyLightingMode(scaled, 'contrast');
        const res = await w.recognize(scaled);
        const raw = (res && res.data && res.data.text) || '';
        const conf = Math.min(1, Math.max(0, Number((res && res.data && res.data.confidence) || 0) / 100));
        if (!opts.forceForeign) {
          const tr = extractTurkishPlateDetailed(raw);
          if (tr) {
            return {
              plate: tr.plate,
              rawText: raw.trim(),
              compact: compactPlate(tr.plate),
              isForeign: false,
              region: 'Turkey',
              regionProb: conf,
              topRegions: [{ region: 'Turkey', prob: conf }],
              countryLabel: countryLabelFor('Turkey'),
              ocrConf: conf,
              minSlotP: conf,
              charConfs: [],
              edits: tr.edits,
              exact: tr.exact,
              detScore: conf,
              box: null,
              angleDeg: 0,
              variantUsed: 'tesseract',
              cropDataUrl: '',
              variantCount: 1
            };
          }
        }
        const f = extractForeignPlateFallback(raw);
        if (f) {
          return {
            ...f,
            ocrConf: conf,
            minSlotP: conf,
            charConfs: [],
            detScore: conf,
            box: null,
            angleDeg: 0,
            variantUsed: 'tesseract',
            cropDataUrl: '',
            variantCount: 1
          };
        }
        return null;
      } catch (e) {
        console.warn('Tesseract fallback error:', e);
        return null;
      }
    }
  };

  global.KmoAlprEngine = Engine;
})(typeof window !== 'undefined' ? window : globalThis);
