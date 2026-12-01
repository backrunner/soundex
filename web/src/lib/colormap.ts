const LUT = (() => {
  const stops: ReadonlyArray<readonly [number, readonly [number, number, number]]> = [
    [0.0, [4, 7, 17]],
    [0.2, [15, 29, 71]],
    [0.45, [14, 116, 144]],
    [0.7, [34, 211, 238]],
    [0.88, [250, 204, 21]],
    [1.0, [255, 251, 235]]
  ];

  const table = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let j = 0; j < stops.length - 1; j++) {
      if (t >= stops[j][0] && t <= stops[j + 1][0]) {
        s0 = stops[j];
        s1 = stops[j + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const f = (t - s0[0]) / span;
    table[i * 3] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * f);
    table[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * f);
    table[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * f);
  }
  return table;
})();

/** Map dBFS magnitude in [-100, 0] to RGB bytes. */
export function dbfsToRgb(db: number, minDb = -100, maxDb = 0): [number, number, number] {
  const norm = Math.max(0, Math.min(1, (db - minDb) / Math.max(1, maxDb - minDb)));
  const idx = Math.min(255, Math.max(0, Math.round(norm * 255))) * 3;
  return [LUT[idx], LUT[idx + 1], LUT[idx + 2]];
}
