import { describe, expect, it } from 'vitest';
import { BufferAttribute, BufferGeometry, Mesh, Object3D } from 'three';
import { collectDetailBindings, applyDetailDelta } from './detailBindings';

function make() {
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array([10, 20, 30]), 3));
  g.setAttribute('normal', new BufferAttribute(new Float32Array([0, 0, 1]), 3));
  g.setAttribute('_eha_bind_ids', new BufferAttribute(new Float32Array([0, 1, 2]), 3));
  g.setAttribute('_eha_bind_weights', new BufferAttribute(new Float32Array([.5, .25, .25]), 3));
  const m = new Mesh(g); m.name = 'detail'; const root = new Object3D(); root.add(m);
  return { root, g };
}

describe('V20 detail deformation', () => {
  it('keeps dense identity at zero, transfers only proxy deltas, and resets exactly', () => {
    const { root } = make(); const b = collectDetailBindings(root, 3)[0]!;
    const base = new Float32Array([0,0,0, 1,0,0, 0,1,0]);
    applyDetailDelta(b, base, base);
    expect(Array.from(b.edited.getAttribute('position').array)).toEqual([10,20,30]);
    const edited = base.slice(); edited[2] = 2;
    applyDetailDelta(b, base, edited);
    expect(Array.from(b.edited.getAttribute('position').array)).toEqual([10,20,31]);
    expect(Array.from(b.original.getAttribute('position').array)).toEqual([10,20,30]);
    applyDetailDelta(b, base, base);
    expect(Array.from(b.edited.getAttribute('position').array)).toEqual([10,20,30]);
  });
  it('rejects an invalid proxy binding', () => {
    const { root, g } = make(); g.getAttribute('_eha_bind_ids').setX(0, 7);
    expect(() => collectDetailBindings(root, 3)).toThrow();
  });
});
