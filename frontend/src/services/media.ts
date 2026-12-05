import { AppError } from '@/core/errors';

const SUPPORTED_IMAGE_TYPES = new Set(['image/jpeg', 'image/png']);
const SUPPORTED_VIDEO_TYPES = new Set(['video/mp4', 'video/webm', 'video/quicktime']);
const MAX_IMAGE_EDGE = 4096;

/**
 * Fotoğrafı API'nin kabul ettiği biçime getirir (sözleşme §2):
 *  - JPEG/PNG açılabiliyorsa olduğu gibi gönderilir,
 *  - tarayıcının açabildiği başka biçimler (WebP, Safari'de HEIC…) JPEG'e çevrilir,
 *  - açılamayan dosyada anlaşılır hata verilir.
 */
export async function prepareImageFile(file: File): Promise<File> {
  const type = (file.type || guessType(file.name)).toLowerCase();
  if (type && !type.startsWith('image/')) {
    throw new AppError({ code: 'UNSUPPORTED_INPUT', message: 'Bu dosya bir fotoğraf değil. JPEG veya PNG seçin.' });
  }

  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch (cause) {
    if (SUPPORTED_IMAGE_TYPES.has(type)) {
      throw new AppError({ code: 'INVALID_IMAGE', cause });
    }
    throw new AppError({
      code: 'UNSUPPORTED_INPUT',
      message: 'Bu fotoğraf biçimi bu tarayıcıda açılamıyor. JPEG veya PNG seçin.',
      cause,
    });
  }

  try {
    if (SUPPORTED_IMAGE_TYPES.has(type)) return file;
    return await convertToJpeg(bitmap, file.name);
  } finally {
    bitmap.close();
  }
}

export function prepareVideoFile(file: File): File {
  const type = (file.type || guessType(file.name)).toLowerCase();
  if (!SUPPORTED_VIDEO_TYPES.has(type)) {
    throw new AppError({ code: 'UNSUPPORTED_INPUT', message: 'Video MP4, WebM veya MOV olmalı.' });
  }
  return file;
}

async function convertToJpeg(bitmap: ImageBitmap, originalName: string): Promise<File> {
  const scale = Math.min(1, MAX_IMAGE_EDGE / Math.max(bitmap.width, bitmap.height));
  const width = Math.round(bitmap.width * scale);
  const height = Math.round(bitmap.height * scale);
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context) throw new AppError({ code: 'UNSUPPORTED_INPUT' });
  context.drawImage(bitmap, 0, 0, width, height);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
  if (!blob) throw new AppError({ code: 'UNSUPPORTED_INPUT' });
  const name = originalName.replace(/\.[^.]+$/, '') + '.jpg';
  return new File([blob], name, { type: 'image/jpeg', lastModified: Date.now() });
}

function guessType(name: string): string {
  const extension = name.split('.').pop()?.toLowerCase();
  switch (extension) {
    case 'jpg':
    case 'jpeg':
      return 'image/jpeg';
    case 'png':
      return 'image/png';
    case 'webp':
      return 'image/webp';
    case 'heic':
    case 'heif':
      return 'image/heic';
    case 'mp4':
      return 'video/mp4';
    case 'webm':
      return 'video/webm';
    case 'mov':
      return 'video/quicktime';
    default:
      return '';
  }
}

export interface PickOptions {
  accept: string;
  capture?: 'user' | 'environment';
}

/** Gizli bir dosya girdisiyle dosya seçtirir. Kullanıcı vazgeçerse null döner. */
export function pickFile(options: PickOptions): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = options.accept;
    if (options.capture) input.setAttribute('capture', options.capture);
    input.style.display = 'none';
    const finish = (file: File | null) => {
      input.remove();
      resolve(file);
    };
    input.addEventListener('change', () => finish(input.files?.[0] ?? null), { once: true });
    input.addEventListener('cancel', () => finish(null), { once: true });
    document.body.appendChild(input);
    input.click();
  });
}

export const IMAGE_ACCEPT = 'image/jpeg,image/png,image/*';
export const VIDEO_ACCEPT = 'video/mp4,video/webm,video/quicktime';
