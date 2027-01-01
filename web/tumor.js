// Image math for the browser demo. Each function copies one step of predict.py, data.py or demo/app.py, so the page
// shows the same result as the Python app. Images are 256x256 RGBA arrays, as a canvas returns them.

export const MODEL_SIZE = 256;
export const DISPLAY_SIZE = 768;

const FLAIR_CHANNEL = 1;
const DISPLAY_PERCENTILE = 99.7;
const DISPLAY_GAMMA = 0.85;

/** Returns the model's input for one slice: RGB, each channel divided by its brightest pixel (data.normalize_images). */
export function toModelInput(rgba) {
  const pixels = rgba.length / 4;
  const brightest = [1, 1, 1];
  for (let i = 0; i < pixels; i++) {
    for (let channel = 0; channel < 3; channel++) {
      brightest[channel] = Math.max(brightest[channel], rgba[i * 4 + channel]);
    }
  }
  const input = new Float32Array(pixels * 3);
  for (let i = 0; i < pixels; i++) {
    for (let channel = 0; channel < 3; channel++) {
      input[i * 3 + channel] = rgba[i * 4 + channel] / brightest[channel];
    }
  }
  return input;
}

/** Returns 1 for each pixel the model calls tumor and 0 elsewhere (predict.predict_tumor). */
export function toMask(probabilities) {
  return Uint8Array.from(probabilities, (probability) => (probability > 0.5 ? 1 : 0));
}

/** Returns the slice's FLAIR channel as contrast-stretched gray RGBA, for display only (app.to_display_gray). */
export function toDisplayGray(rgba) {
  const pixels = rgba.length / 4;
  const brightest = Math.max(percentile(rgba, pixels, DISPLAY_PERCENTILE), 1);
  const gray = new Uint8ClampedArray(rgba.length);
  for (let i = 0; i < pixels; i++) {
    const value = Math.floor(Math.min(rgba[i * 4 + FLAIR_CHANNEL] / brightest, 1) ** DISPLAY_GAMMA * 255);
    gray.set([value, value, value, 255], i * 4);
  }
  return gray;
}

/** Returns the mask at 768x768: enlarged smoothly, then thresholded, so the outline isn't blocky (app.draw_tumor). */
export function enlargeMask(mask) {
  const scale = MODEL_SIZE / DISPLAY_SIZE;
  const enlarged = new Uint8Array(DISPLAY_SIZE * DISPLAY_SIZE);
  for (let y = 0; y < DISPLAY_SIZE; y++) {
    const [top, bottom, down] = sourcePosition(y, scale);
    for (let x = 0; x < DISPLAY_SIZE; x++) {
      const [left, right, across] = sourcePosition(x, scale);
      const upper = mask[top * MODEL_SIZE + left] * (1 - across) + mask[top * MODEL_SIZE + right] * across;
      const lower = mask[bottom * MODEL_SIZE + left] * (1 - across) + mask[bottom * MODEL_SIZE + right] * across;
      enlarged[y * DISPLAY_SIZE + x] = upper * (1 - down) + lower * down > 0.5 ? 1 : 0;
    }
  }
  return enlarged;
}

/** Returns the index of every tumor pixel on the tumor's edge: next to a non-tumor pixel or the image border. */
export function findEdges(mask, size) {
  const edges = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      if (!mask[i]) continue;
      const onBorder = x === 0 || y === 0 || x === size - 1 || y === size - 1;
      if (onBorder || !mask[i - 1] || !mask[i + 1] || !mask[i - size] || !mask[i + size]) edges.push(i);
    }
  }
  return edges;
}

/** Returns where the divider starts, in percent: 50, unless the whole tumor is left of 60%, where the outline
 * (drawn right of the divider) would be hidden; then just left of the tumor (app.divider_position). */
export function dividerPosition(mask) {
  let first = MODEL_SIZE;
  let last = -1;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const column = i % MODEL_SIZE;
    first = Math.min(first, column);
    last = Math.max(last, column);
  }
  if (last < 0 || last > MODEL_SIZE * 0.6) return 50;
  return Math.max(10, Math.round((100 * first) / MODEL_SIZE) - 5);
}

/** Returns the caption's HTML for a mask (app.describe_tumor). */
export function describeTumor(mask) {
  const area = mask.reduce((sum, value) => sum + value, 0);
  if (area === 0) return "No tumor found in this slice.";
  // Rounded like Python's f"{x:.1%}" in demo/app.py, which rounds exact halves to even (6.25 to 6.2).
  const share = ((100 * area) / mask.length).toLocaleString("en-US", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
    roundingMode: "halfEven",
  });
  return `Predicted tumor: <b>${area.toLocaleString("en-US")} px</b> <span class="muted">(${share}% of the slice)</span>`;
}

// numpy.percentile's default: linear interpolation between the two nearest ranks. Counts values instead of sorting,
// since they are whole numbers from 0 to 255.
function percentile(rgba, pixels, percent) {
  const counts = new Uint32Array(256);
  for (let i = 0; i < pixels; i++) counts[rgba[i * 4 + FLAIR_CHANNEL]]++;
  const rank = ((pixels - 1) * percent) / 100;
  const below = Math.floor(rank);
  const lower = valueAtRank(counts, below);
  const upper = valueAtRank(counts, Math.min(below + 1, pixels - 1));
  return lower + (upper - lower) * (rank - below);
}

function valueAtRank(counts, rank) {
  let seen = 0;
  for (let value = 0; value < counts.length; value++) {
    seen += counts[value];
    if (seen > rank) return value;
  }
  return counts.length - 1;
}

// OpenCV's INTER_LINEAR sampling: pixel centers line up, and positions past either edge use the edge pixel.
function sourcePosition(target, scale) {
  const position = (target + 0.5) * scale - 0.5;
  if (position <= 0) return [0, 0, 0];
  if (position >= MODEL_SIZE - 1) return [MODEL_SIZE - 1, MODEL_SIZE - 1, 0];
  const before = Math.floor(position);
  return [before, before + 1, position - before];
}
