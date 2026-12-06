/**
 * Deklanşör sesi: kare çekildiğinde kısa, mekanik bir "tık". Ses dosyası yoktur; Web Audio ile
 * üretilir (iki kısa, süzülmüş gürültü atımı: perde açılır ve kapanır).
 *
 * Tarayıcılar sesi ancak kullanıcı sayfayla etkileşince açar. Kamera sayfası bir düğmeyle açıldığı
 * için bu koşul sağlanır; yine de bağlam askıdaysa sessizce geçilir (çekim sesten bağımsızdır).
 */
export class ShutterSound {
  private context: AudioContext | null = null;
  private noise: AudioBuffer | null = null;

  /** Bağlamı önceden hazırlar (ilk çekimde gecikme olmasın). Kullanıcı etkileşiminden sonra çağrılmalı. */
  prime(): void {
    const ctx = this.ensure();
    if (ctx?.state === 'suspended') void ctx.resume().catch(() => undefined);
  }

  play(): void {
    const ctx = this.ensure();
    if (!ctx || !this.noise) return;
    if (ctx.state === 'suspended') void ctx.resume().catch(() => undefined);
    const now = ctx.currentTime + 0.005;
    this.click(ctx, now, 0.55, 3200);
    this.click(ctx, now + 0.065, 0.32, 2400);
  }

  close(): void {
    void this.context?.close().catch(() => undefined);
    this.context = null;
    this.noise = null;
  }

  private ensure(): AudioContext | null {
    if (this.context) return this.context;
    const Ctor = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return null;
    try {
      const ctx = new Ctor();
      const length = Math.round(ctx.sampleRate * 0.04);
      const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
      const data = buffer.getChannelData(0);
      for (let i = 0; i < length; i++) data[i] = Math.random() * 2 - 1;
      this.context = ctx;
      this.noise = buffer;
      return ctx;
    } catch {
      return null;
    }
  }

  /** Tek atım: yüksek geçiren süzgeçten geçmiş gürültü, ~25 ms içinde sönen zarf. */
  private click(ctx: AudioContext, at: number, level: number, cutoff: number): void {
    const source = ctx.createBufferSource();
    source.buffer = this.noise;
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = cutoff;
    filter.Q.value = 0.9;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(level, at + 0.0015);
    gain.gain.exponentialRampToValueAtTime(0.0008, at + 0.028);
    source.connect(filter).connect(gain).connect(ctx.destination);
    source.start(at);
    source.stop(at + 0.04);
  }
}
