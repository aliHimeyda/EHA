/**
 * Alperen'in burun deformasyon modülü (../nose-editor). Matematik ve doğrulama orada yaşar;
 * bu dosya yalnızca Ali'nin kodunun kullandığı parçaları dışarı açar.
 *
 *  - createNoseEditor: GLB geometrisini ve rig'i doğrular, kişiye özel çerçeveyi bir kez kurar.
 *  - applyNoseParameters: altı mutlak değerden yeni köşe konumları (dönen dizi editöre aittir).
 *  - editor.computeNormals: UV dikişinde kesintisiz normaller (öncesi ve sonrası aynı yöntemle).
 *  - isNearKnownLimit: geometriyi değiştirmeyen, ölçülmüş bilinen sınır uyarısı.
 */
export { createNoseEditor, applyNoseParameters, NoseEditorError, isNearKnownLimit } from '@nose-editor/index';
export type { NoseEditor, NoseRig } from '@nose-editor/index';
