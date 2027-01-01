// Run from the repo folder: node --test
import assert from "node:assert/strict";
import { test } from "node:test";

import { describeTumor, dividerPosition, enlargeMask, findEdges, toDisplayGray, toModelInput } from "../web/tumor.js";

const SIZE = 256;
const ROW = 100;

function maskWithColumns(first, last) {
  return new Uint8Array(SIZE * SIZE).fill(1, ROW * SIZE + first, ROW * SIZE + last + 1);
}

function imageWithFirstPixel(red, green, blue) {
  const rgba = new Uint8ClampedArray(SIZE * SIZE * 4);
  rgba.set([red, green, blue, 255]);
  return rgba;
}

test("divider starts in the middle when there is no tumor", () => {
  assert.equal(dividerPosition(new Uint8Array(SIZE * SIZE)), 50);
});

test("divider starts in the middle when the tumor reaches the right side", () => {
  assert.equal(dividerPosition(maskWithColumns(200, 220)), 50);
});

test("divider starts just left of a tumor on the left side", () => {
  assert.equal(dividerPosition(maskWithColumns(40, 80)), 11);
});

test("caption says so when there is no tumor", () => {
  assert.match(describeTumor(new Uint8Array(SIZE * SIZE)), /No tumor found in this slice\./);
});

test("caption gives the tumor area in pixels", () => {
  assert.match(describeTumor(new Uint8Array(SIZE * SIZE).fill(1, 0, 2412)), /<b>2,412 px<\/b>/);
});

test("caption gives the tumor's share of the slice", () => {
  assert.match(describeTumor(new Uint8Array(SIZE * SIZE).fill(1, 0, 2412)), /\(3\.7% of the slice\)/);
});

test("caption rounds an exact half to even, like Python", () => {
  assert.match(describeTumor(new Uint8Array(SIZE * SIZE).fill(1, 0, 4096)), /\(6\.2% of the slice\)/);
});

test("model input divides each channel by its brightest pixel", () => {
  assert.deepEqual(Array.from(toModelInput(imageWithFirstPixel(100, 50, 0)).slice(0, 3)), [1, 1, 0]);
});

test("display shows the brightest FLAIR pixel as white", () => {
  assert.equal(toDisplayGray(imageWithFirstPixel(0, 200, 0))[0], 255);
});

test("display ignores the other two channels", () => {
  assert.equal(toDisplayGray(imageWithFirstPixel(255, 0, 255))[0], 0);
});

test("enlarging a one-pixel tumor gives OpenCV's 5-pixel plus shape", () => {
  const mask = new Uint8Array(SIZE * SIZE);
  mask[128 * SIZE + 128] = 1;

  const enlarged = enlargeMask(mask);

  assert.equal(enlarged.reduce((sum, value) => sum + value, 0), 5);
});

test("edges of a filled 3x3 block are its 8 outer pixels", () => {
  const mask = new Uint8Array(SIZE * SIZE).fill(1, 10 * SIZE + 10, 10 * SIZE + 13);
  mask.fill(1, 11 * SIZE + 10, 11 * SIZE + 13);
  mask.fill(1, 12 * SIZE + 10, 12 * SIZE + 13);

  assert.equal(findEdges(mask, SIZE).length, 8);
});
