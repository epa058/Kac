// Colours of the dark theme, shared by the 2D plane, the 3D scene, the inset and the
// thumbnails. The panels use the same values as CSS variables (style.css).
//
//   aqua    the polygon being edited, the accent of the controls, u < 0
//   orange  u > 0
//   gold    the reconstruction from (omega, Lambda): dashed boundary and its points;
//           also the colour of cautions (⚠) in the panels
//   violet  the best-fit polygon
//   pink    errors, refused moves, poorly determined points
//   white   the fixed polygon once the modes are computed, nodal lines

export const C = {
  bg: '#0a0e16',
  gridMinor: '#141b28',
  gridMajor: '#222c3e',
  axis: '#5d6c86',
  text: '#e6edf3',
  muted: '#8b98ad',
  halo: 'rgba(10,14,22,0.92)',     // outline behind text drawn on the canvases
  aqua: '#00e5ff',
  orange: '#ff9f1c',
  gold: '#ffd60a',
  violet: '#b47cff',
  pink: '#ff4f9a',
  white: '#f5f7fa',
};

// Names used in the panel texts, so that they match the drawing.
export const NAMES = { recon: 'gold', fit: 'violet', warn: 'pink' };

export function rgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}
export function rgba(hex, a) {
  const [r, g, b] = rgb(hex);
  return `rgba(${r},${g},${b},${a})`;
}
export function hexNum(hex) { return parseInt(hex.slice(1), 16); }
