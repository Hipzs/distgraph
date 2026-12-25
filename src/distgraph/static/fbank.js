// Ce que le modèle de dictée « voit » du son : l'énergie dans 80 bandes de fréquences, toutes les 10 ms.
// Mêmes réglages que Kaldi, avec lesquels le modèle a été entraîné (16 kHz, fenêtre de 25 ms).
const SIZE = 400, HOP = 160, FFT = 512, BINS = 80, LOW = 20, HIGH = 7600, FLOOR = 1.1920929e-7;
const mel = f => 1127 * Math.log(1 + f / 700);
const windowed = Float64Array.from({ length: SIZE }, (_, i) => (.5 - .5 * Math.cos(2 * Math.PI * i / (SIZE - 1))) ** .85);
const bands = Array.from({ length: BINS }, (_, b) => {
  const step = (mel(HIGH) - mel(LOW)) / (BINS + 1), left = mel(LOW) + b * step, center = left + step, right = center + step, out = [];
  for (let k = 0; k < FFT / 2; k++) {
    const m = mel(k * 16000 / FFT);
    if (m > left && m < right) out.push([k, m <= center ? (m - left) / step : (right - m) / step]);
  }
  return out;
});
const cos = Float64Array.from({ length: FFT / 2 }, (_, i) => Math.cos(2 * Math.PI * i / FFT)), sin = Float64Array.from({ length: FFT / 2 }, (_, i) => -Math.sin(2 * Math.PI * i / FFT));
function fft(re, im) {
  for (let i = 1, j = 0; i < FFT; i++) {
    let bit = FFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; }
  }
  for (let len = 2; len <= FFT; len <<= 1) for (let i = 0, half = len / 2, step = FFT / len; i < FFT; i += len) for (let k = 0; k < half; k++) {
    const a = i + k, b = a + half, c = cos[k * step], s = sin[k * step], x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c;
    re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
  }
}
export class Fbank {
  frames = [];
  #sound = null;
  add(block) {
    // Le tout début est complété en miroir : la première fenêtre est centrée sur les 10 premières ms.
    const old = this.#sound ?? Float32Array.from({ length: (SIZE - HOP) / 2 }, (_, i) => block[(SIZE - HOP) / 2 - 1 - i] ?? 0);
    const all = new Float32Array(old.length + block.length);
    all.set(old); all.set(block, old.length);
    let at = 0;
    for (; at + SIZE <= all.length; at += HOP) this.frames.push(this.#frame(all.subarray(at, at + SIZE)));
    this.#sound = all.slice(at);
  }
  #frame(x) {
    const re = new Float64Array(FFT), im = new Float64Array(FFT);
    let mean = 0;
    for (const v of x) mean += v / SIZE;
    for (let i = 0; i < SIZE; i++) re[i] = (x[i] - mean - .97 * (x[Math.max(0, i - 1)] - mean)) * windowed[i];
    fft(re, im);
    return Float32Array.from(bands, band => {
      let e = 0;
      for (const [k, w] of band) e += w * (re[k] * re[k] + im[k] * im[k]);
      return Math.log(Math.max(e, FLOOR));
    });
  }
}
