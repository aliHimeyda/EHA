import { Vector3 } from 'three';
import type { StandardView } from '@/contracts';

/**
 * Baş uzayı (sözleşme §4): +X kişinin solu, +Y yukarı, +Z yüzden ileri.
 * `right_45`: ön kamerayı +Z'den +X yönüne 45° taşımak — baş kendi sağına dönmüş görünür.
 * Değerler kameranın hedeften hangi yönde durduğunu gösterir.
 */
const S45 = Math.SQRT1_2;

export const VIEW_DIRECTIONS: Readonly<Record<StandardView, Vector3>> = {
  front: new Vector3(0, 0, 1),
  right_45: new Vector3(S45, 0, S45),
  right_90: new Vector3(1, 0, 0),
  left_45: new Vector3(-S45, 0, S45),
  left_90: new Vector3(-1, 0, 0),
  // Alt görünüm: çenenin altından, burun ucu ekranın üstüne bakacak biçimde
  base: new Vector3(0, -0.87, 0.5).normalize(),
};

export interface CameraPose {
  position: [number, number, number];
  target: [number, number, number];
}
