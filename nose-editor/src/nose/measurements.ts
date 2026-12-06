// Olcumler (tasarim notu §4 ve §8). Hepsi metre konumlardan; sonuc mm veya derece.
// Ali F15 cizgileri icin measureProfile'i, dogrulama testleri measureToolChange'i kullanir.

import type { ExtraToolId, NoseEditor, NoseToolId, RigAnchor, Vec3 } from "./types";
import { WIDTH_ANCHOR_PAIRS } from "./toolSpecs";

/** YZ (profil) duzleminde b->a ve b->c vektorleri arasindaki aci (derece, 0..180). */
export function profileAngleDeg(a: Vec3, b: Vec3, c: Vec3): number {
  const y1 = a[1] - b[1], z1 = a[2] - b[2], y2 = c[1] - b[1], z2 = c[2] - b[2];
  return (Math.atan2(Math.abs(z1 * y2 - y1 * z2), y1 * y2 + z1 * z2) * 180) / Math.PI;
}

/** YZ duzleminde v0'dan v1'e isaretli aci (derece). Pozitif = +Z'den +Y'ye (uc yukari). */
export function signedProfileRotationDeg(v0: Vec3, v1: Vec3): number {
  const cross = v0[2] * v1[1] - v0[1] * v1[2];
  const dot = v0[1] * v1[1] + v0[2] * v1[2];
  return (Math.atan2(cross, dot) * 180) / Math.PI;
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

export interface ProfileMeasurements {
  /** Alin-burun acisi: YZ'de ∠(glabella, nasion, nose_tip). */
  nasofrontalDeg: number;
  /** Burun-dudak acisi (arac tanimi): YZ'de ∠(nose_tip, subnasale, labrale_superius). tip_rotation ile tam theta degisir. */
  nasolabialDeg: number;
  /** Goode orani: (nose_tip.z - alar_crease.z ort.) / |nose_tip - nasion|_YZ. */
  goodeRatio: number;
  /** Burun uzunlugu: |nose_tip - nasion| YZ duzleminde (mm). */
  nasalLengthMm: number;
  /** Uc cikikligi: nose_tip.z - alar_crease.z ort. (mm). */
  tipProjectionMm: number;
  /** Genislikler: anchor ciftinin X farki (mm). */
  tipWidthMm: number;
  alarBaseWidthMm: number;
  bridgeWidthMm: number;
}

export function measureProfile(an: Record<RigAnchor, Vec3>): ProfileMeasurements {
  const n = an.nasion, prn = an.nose_tip;
  const acZ = (an.alar_crease_left[2] + an.alar_crease_right[2]) / 2;
  const lenYZ = Math.hypot(prn[1] - n[1], prn[2] - n[2]);
  return {
    nasofrontalDeg: profileAngleDeg(an.glabella, n, prn),
    nasolabialDeg: profileAngleDeg(prn, an.subnasale, an.labrale_superius),
    goodeRatio: (prn[2] - acZ) / lenYZ,
    nasalLengthMm: lenYZ * 1000,
    tipProjectionMm: (prn[2] - acZ) * 1000,
    tipWidthMm: (an.tip_left[0] - an.tip_right[0]) * 1000,
    alarBaseWidthMm: (an.alar_base_left[0] - an.alar_base_right[0]) * 1000,
    bridgeWidthMm: (an.bridge_left[0] - an.bridge_right[0]) * 1000,
  };
}

export interface ToolChange {
  /** Aracin kendi biriminde olculen deger (mm veya derece); kaydirici degeriyle karsilastirilir. */
  measured: number;
  /** Ek olcumler (arac turune gore): sol/sag ayri hareket, dik bilesen, yaricap degisimi vb. */
  extra: Record<string, number>;
}

/**
 * Bir aracin referans olcumu: once/sonra konumlarindan (tasarim notu §4).
 *  tip_projection: nose_tip Δz;  dorsal_hump: dorsal_peak yer degistirmesi · n_hat;
 *  genislikler: X farkindaki degisim;  tip_rotation: (nose_tip - pivot) vektorunun YZ'deki isaretli donusu.
 */
export function measureToolChange(editor: NoseEditor, before: Float32Array, after: Float32Array, tool: NoseToolId | ExtraToolId): ToolChange {
  const b = editor.anchorPositions(before), a = editor.anchorPositions(after);
  const mm = 1000;
  switch (tool) {
    case "tip_projection": {
      const d = sub(a.nose_tip, b.nose_tip);
      return { measured: d[2] * mm, extra: { dx_mm: d[0] * mm, dy_mm: d[1] * mm } };
    }
    case "dorsal_hump": {
      const d = sub(a.dorsal_peak, b.dorsal_peak), n = editor.frame.humpDirection;
      const along = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
      const perp = Math.hypot(d[0] - along * n[0], d[1] - along * n[1], d[2] - along * n[2]);
      return { measured: along * mm, extra: { perpendicular_mm: perp * mm } };
    }
    case "nose_length": {
      // Burun uzunlugu measureProfile ile ayni tanim: |nasion - nose_tip| YZ (profil) duzleminde.
      // Ek: ucun bu dogruya dik hareketi ve nasion hareketi (0 olmali).
      const yz = (p: Vec3, q: Vec3) => Math.hypot(p[1] - q[1], p[2] - q[2]);
      const len0 = yz(b.nose_tip, b.nasion), len1 = yz(a.nose_tip, a.nasion);
      const d = sub(a.nose_tip, b.nose_tip), u = editor.frame.lengthDirection;
      const along = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
      const perp = Math.hypot(d[0] - along * u[0], d[1] - along * u[1], d[2] - along * u[2]);
      return { measured: (len1 - len0) * mm, extra: { perpendicular_mm: perp * mm, nasion_move_mm: Math.hypot(...sub(a.nasion, b.nasion)) * mm } };
    }
    case "tip_rotation": {
      const c = editor.frame.rotationPivot;
      const v0 = sub(b.nose_tip, c), v1 = sub(a.nose_tip, c);
      const r0 = Math.hypot(v0[1], v0[2]), r1 = Math.hypot(v1[1], v1[2]);
      const nla0 = profileAngleDeg(b.nose_tip, b.subnasale, b.labrale_superius);
      const nla1 = profileAngleDeg(a.nose_tip, a.subnasale, a.labrale_superius);
      return {
        measured: signedProfileRotationDeg(v0, v1),
        extra: { radius_change_mm: (r1 - r0) * mm, tip_dx_mm: (a.nose_tip[0] - b.nose_tip[0]) * mm, nasolabial_change_deg: nla1 - nla0 },
      };
    }
    default: {
      const [l, r] = WIDTH_ANCHOR_PAIRS[tool];
      const dl = a[l][0] - b[l][0], dr = a[r][0] - b[r][0];
      return { measured: (dl - dr) * mm, extra: { left_dx_mm: dl * mm, right_dx_mm: dr * mm } };
    }
  }
}
