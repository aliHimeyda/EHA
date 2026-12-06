import { afterEach, describe, expect, it, vi } from 'vitest';
import { getDisplayMode, isDisplayMode, setDisplayMode } from './displayMode';

describe('displayMode', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('accepts only the four server modes', () => {
    expect(['direct', 'flame', 'remesh', 'ict'].every(isDisplayMode)).toBe(true);
    expect(isDisplayMode('backing')).toBe(false);
    expect(isDisplayMode(undefined)).toBe(false);
  });

  it('remembers the chosen mode and ignores corrupt storage', () => {
    const store = new Map<string, string>();
    vi.stubGlobal('localStorage', { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v) });
    expect(getDisplayMode()).toBeNull();
    setDisplayMode('ict');
    expect(getDisplayMode()).toBe('ict');
    store.set('eha.displayMode', '<script>');
    expect(getDisplayMode()).toBeNull();
  });
});
