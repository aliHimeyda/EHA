import type { NoseToolId } from '@/contracts';
import { editorActions } from '@/state/actions';

/**
 * Kaydırıcıyı editör eylemlerine bağlar. Tek sürüklemede oluşan ara kareler
 * tek geçmiş kaydı olur (geri al son tamamlanan hareketin öncesine döner).
 */
export function bindToolSlider(input: HTMLInputElement, getTool: () => NoseToolId): () => void {
  const begin = () => editorActions.beginGesture();
  const end = () => editorActions.endGesture();
  const onInput = () => editorActions.setParameter(getTool(), Number(input.value));

  input.addEventListener('pointerdown', begin);
  input.addEventListener('touchstart', begin, { passive: true });
  input.addEventListener('input', onInput);
  input.addEventListener('change', end);
  input.addEventListener('pointerup', end);
  input.addEventListener('pointercancel', end);
  input.addEventListener('touchend', end);
  return () => {
    input.removeEventListener('pointerdown', begin);
    input.removeEventListener('touchstart', begin);
    input.removeEventListener('input', onInput);
    input.removeEventListener('change', end);
    input.removeEventListener('pointerup', end);
    input.removeEventListener('pointercancel', end);
    input.removeEventListener('touchend', end);
  };
}

/** İzi sıfır noktasından değere kadar doldurur (iki yönlü araçlarda değişimin yönü görünür). */
export function paintSliderFill(input: HTMLInputElement, min: number, max: number, value: number): void {
  const span = max - min || 1;
  const zero = (0 - min) / span;
  const current = (value - min) / span;
  input.style.setProperty('--fill-a', String(Math.min(zero, current)));
  input.style.setProperty('--fill-b', String(Math.max(zero, current)));
}
