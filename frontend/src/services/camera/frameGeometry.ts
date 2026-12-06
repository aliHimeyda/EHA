/**
 * `object-fit: cover` ile kutuya yerleşen kaynağın dönüşümü. Video ve üstteki çizim katmanı aynı
 * boyutta ve aynı CSS aynalamasıyla (`scaleX(-1)`) gösterilir; bu yüzden noktalar aynalanmamış
 * koordinatlarda eşlenir ve ayna ikisine birlikte uygulanır.
 */
export interface CoverTransform {
  scale: number;
  offsetX: number;
  offsetY: number;
}

export function coverTransform(sourceWidth: number, sourceHeight: number, boxWidth: number, boxHeight: number): CoverTransform {
  if (sourceWidth <= 0 || sourceHeight <= 0) return { scale: 1, offsetX: 0, offsetY: 0 };
  const scale = Math.max(boxWidth / sourceWidth, boxHeight / sourceHeight);
  return {
    scale,
    offsetX: (boxWidth - sourceWidth * scale) / 2,
    offsetY: (boxHeight - sourceHeight * scale) / 2,
  };
}

/** Normalize (0–1) kaynak noktasını kutu koordinatına çevirir. */
export function mapNormalizedPoint(t: CoverTransform, sourceWidth: number, sourceHeight: number, nx: number, ny: number): { x: number; y: number } {
  return { x: nx * sourceWidth * t.scale + t.offsetX, y: ny * sourceHeight * t.scale + t.offsetY };
}

/**
 * Derinlik bandı: kameraya en yakın nokta (en küçük z, ör. burun ucu) en üst banda, en uzak
 * nokta 0. banda düşer. Yüz ağının çizgileri bu banda göre parlaklık ve kalınlık alır.
 */
export function depthBand(z: number, zNear: number, zFar: number, bands: number): number {
  const span = zFar - zNear;
  if (!(span > 1e-6)) return bands - 1;
  const nearness = Math.min(1, Math.max(0, (zFar - z) / span));
  return Math.min(bands - 1, Math.floor(nearness * bands));
}

/**
 * Yüz kabartması: her noktanın yüze en iyi oturan düzlemden ne kadar öne çıktığı (piksel).
 * Kameraya uzaklık yerine yüzün kendi düzlemi kullanıldığı için baş dönse de burun en yüksek,
 * dudaklar orta, göz çukurları ve yüz kenarı en alçak kalır. Noktalar MediaPipe biçimindedir:
 * x, y görüntüye göre normalize; z, x ile aynı ölçekte ve küçük değer kameraya yakın.
 */
export function faceRelief(points: ReadonlyArray<{ x: number; y: number; z: number }>, width: number, height: number, noseIndex = 1): Float32Array {
  const n = points.length;
  const out = new Float32Array(n);
  if (n < 3) return out;
  let cx = 0, cy = 0, cz = 0;
  for (const p of points) {
    cx += p.x * width;
    cy += p.y * height;
    cz += p.z * width;
  }
  cx /= n;
  cy /= n;
  cz /= n;
  // Kovaryans
  let xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
  for (const p of points) {
    const dx = p.x * width - cx, dy = p.y * height - cy, dz = p.z * width - cz;
    xx += dx * dx; xy += dx * dy; xz += dx * dz; yy += dy * dy; yz += dy * dz; zz += dz * dz;
  }
  // En küçük özdeğerin vektörü (düzlem normali): (iz·I − C) üzerinde kuvvet yinelemesi.
  const s = xx + yy + zz;
  let v = [0, 0, -1];
  for (let i = 0; i < 40; i++) {
    const nx = (s - xx) * v[0]! - xy * v[1]! - xz * v[2]!;
    const ny = -xy * v[0]! + (s - yy) * v[1]! - yz * v[2]!;
    const nz = -xz * v[0]! - yz * v[1]! + (s - zz) * v[2]!;
    const len = Math.hypot(nx, ny, nz) || 1;
    v = [nx / len, ny / len, nz / len];
  }
  for (let i = 0; i < n; i++) {
    const p = points[i]!;
    out[i] = (p.x * width - cx) * v[0]! + (p.y * height - cy) * v[1]! + (p.z * width - cz) * v[2]!;
  }
  // Yön: burun ucu düzlemin önünde (pozitif) olsun.
  const nose = out[Math.min(noseIndex, n - 1)]!;
  if (nose < 0) for (let i = 0; i < n; i++) out[i] = -out[i]!;
  return out;
}

/** Uzun kenarı `longEdge` olacak şekilde küçültülmüş boyut (büyütülmez). */
export function fitLongEdge(width: number, height: number, longEdge: number): { width: number; height: number } {
  const scale = Math.min(1, longEdge / Math.max(width, height));
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) };
}

/**
 * Netlik ölçüsü: RGBA piksellerinin parlaklığı üzerinde 4 komşulu Laplace operatörünün varyansı.
 * Kenarları keskin görüntüde yüksek, hareket bulanıklığında düşüktür.
 */
export function laplacianVariance(rgba: ArrayLike<number>, width: number, height: number): number {
  if (width < 3 || height < 3) return 0;
  const gray = new Float32Array(width * height);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) gray[i] = 0.299 * rgba[p]! + 0.587 * rgba[p + 1]! + 0.114 * rgba[p + 2]!;
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const v = gray[i - 1]! + gray[i + 1]! + gray[i - width]! + gray[i + width]! - 4 * gray[i]!;
      sum += v;
      sumSq += v * v;
      count++;
    }
  }
  const mean = sum / count;
  return sumSq / count - mean * mean;
}
