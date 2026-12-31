type RGB = [number, number, number]
export const INK: RGB = [10, 23, 48]
const NEGATIVE: RGB = [30, 102, 214]
const POSITIVE: RGB = [242, 100, 48]
const ZERO: RGB = [226, 230, 236]

export const mix = (a: RGB, b: RGB, t: number): RGB => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
]
export const css = ([r, g, b]: RGB) => `rgb(${r | 0} ${g | 0} ${b | 0})`

/** Blue for negative, orange for positive, grey at zero. `limit` maps to full colour. */
export function diverge(value: number, limit: number): RGB {
  const strength = Math.min(1, Math.abs(value) / limit) ** 0.85
  return mix(ZERO, value < 0 ? NEGATIVE : POSITIVE, strength)
}
