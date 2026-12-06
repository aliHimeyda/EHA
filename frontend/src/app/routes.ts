import type { RouteDefinition, RoutePath } from '@/core/router';
import { sessionManager } from '@/model/sessionManager';
import { ComparePage } from '@/pages/compare/ComparePage';
import { EditorPage } from '@/pages/editor/EditorPage';
import { ProcessingPage } from '@/pages/processing/ProcessingPage';
import { CameraCapturePage } from '@/pages/camera/CameraCapturePage';
import { UploadPage } from '@/pages/upload/UploadPage';
import { appStore } from '@/state/appState';

/** Model hazır değilse editör ve karşılaştırma açılmaz; üretim sürüyorsa durum ekranına gidilir. */
const requireModel = (): true | RoutePath => {
  if (sessionManager.current) return true;
  const { status } = appStore.get().reconstruction;
  return status === 'running' || status === 'failed' ? '/processing' : '/upload';
};

export const routes: RouteDefinition[] = [
  { path: '/upload', title: 'Fotoğraf Yükleme', create: () => new UploadPage() },
  { path: '/camera', title: 'Kamerayla Çek', create: () => new CameraCapturePage() },
  {
    path: '/processing',
    title: 'Model Hazırlanıyor',
    create: () => new ProcessingPage(),
    guard: () => {
      const { status } = appStore.get().reconstruction;
      if (status === 'running' || status === 'failed') return true;
      return sessionManager.current ? '/editor' : '/upload';
    },
  },
  { path: '/editor', title: '3B Düzenleme', create: () => new EditorPage(), guard: requireModel },
  { path: '/compare', title: 'Öncesi / Sonrası Karşılaştırması', create: () => new ComparePage(), guard: requireModel },
];
