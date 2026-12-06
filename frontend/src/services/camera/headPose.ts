/** Baş pozu (derece). yaw > 0: kişi kendi sağına döndü; pitch > 0: çene yukarı; roll: yana yatma. */
export interface HeadPose {
  yaw: number;
  pitch: number;
  roll: number;
}

const DEG = 180 / Math.PI;

/**
 * MediaPipe yüz dönüşüm matrisinin (4×4, sütun öncelikli) dönme kısmı R = Ry·Rx·Rz olarak ayrıştırılır.
 * Kanonik yüz modelinde +x kişinin soluna, +z kameraya bakar; kişi kendi sağına döndüğünde burun
 * −x yönüne gider. Bu yüzden yaw işareti çevrilir. Görüntünün aynalanması (önizleme) buna etki etmez:
 * analiz, kameradan gelen aynalanmamış kare üzerinde yapılır.
 */
export function headPoseFromMatrix(data: ArrayLike<number>): HeadPose {
  const r = (row: number, col: number): number => data[col * 4 + row]!;
  const yaw = Math.atan2(r(0, 2), r(2, 2));
  const pitch = Math.asin(Math.max(-1, Math.min(1, -r(1, 2))));
  const roll = Math.atan2(r(1, 0), r(1, 1));
  return { yaw: -yaw * DEG, pitch: -pitch * DEG, roll: roll * DEG };
}

/** Testler ve doğrulama için: verilen pozdan sütun öncelikli 4×4 matris (headPoseFromMatrix'in tersi). */
export function matrixFromHeadPose(pose: HeadPose, translation: [number, number, number] = [0, 0, -50]): number[] {
  const a = -pose.yaw / DEG;
  const b = -pose.pitch / DEG;
  const c = pose.roll / DEG;
  const [ca, sa, cb, sb, cc, sc] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b), Math.cos(c), Math.sin(c)];
  // Ry(a)·Rx(b)·Rz(c)
  const R = [
    [ca * cc + sa * sb * sc, -ca * sc + sa * sb * cc, sa * cb],
    [cb * sc, cb * cc, -sb],
    [-sa * cc + ca * sb * sc, sa * sc + ca * sb * cc, ca * cb],
  ];
  const out = new Array<number>(16).fill(0);
  for (let row = 0; row < 3; row++) for (let col = 0; col < 3; col++) out[col * 4 + row] = R[row]![col]!;
  out[12] = translation[0];
  out[13] = translation[1];
  out[14] = translation[2];
  out[15] = 1;
  return out;
}
