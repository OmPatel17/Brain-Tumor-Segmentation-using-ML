// Runs the demo page: shows the test patients' saved predictions, and runs the model in the browser on uploaded slices.
import {
  DISPLAY_SIZE,
  MODEL_SIZE,
  describeTumor,
  dividerPosition,
  enlargeMask,
  findEdges,
  toDisplayGray,
  toMask,
  toModelInput,
} from "./tumor.js";

const MODEL_URL = "unet.onnx";
// Loaded only when someone uploads a slice. The integrity hashes make the browser refuse a changed file.
const ONNX_RUNTIME = {
  src: "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.js",
  integrity: "sha384-tNxIwEqSlcdvKtUte98AsccPbDKM958LBXB/+3BLS42TTihXHKTWgdqPqXI/lot8",
};
const ONNX_RUNTIME_FILES = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const TIFF_READER = {
  src: "https://cdn.jsdelivr.net/npm/utif@3.1.0/UTIF.js",
  integrity: "sha384-RyBmXHdfZ/Uon+ud+/AqSyWpUWnKYt2tkRG/P4gWoRUGDU+qIAV3tGBPNlYTBZEF",
};
// UTIF opens Deflate-compressed TIFFs with pako, which has to load before it.
const TIFF_INFLATE = {
  src: "https://cdn.jsdelivr.net/npm/pako@1.0.11/dist/pako_inflate.min.js",
  integrity: "sha384-eVEAceNXm4nXk77ToJFE5Yyd50iOqdwXwefI35sH/rqeSTw99+DhTt4CzWZU+xBz",
};

const FIRST_PATIENT = "TCGA_HT_7686_19950629_13";
const OUTLINE_COLOR = [255, 80, 70];
const FILL_OPACITY = 0.25;
// The Gradio demo's cv2.drawContours(thickness=3, lineType=LINE_AA) paints a solid band with soft edges. A solid 4 px
// line over a half-see-through 7 px one colors about as many pixels as it does on the test patients (within 3%).
const OUTLINE_CORE_RADIUS = 2;
const OUTLINE_SOFT_RADIUS = 3.5;
const OUTLINE_SOFT_OPACITY = 0.5;
const KEY_STEP = 2;

const UNREADABLE_FILE = "Couldn't read that file. Upload a PNG, JPG or TIF of one MRI slice.";
const TIFF_READER_FAILED = "Couldn't load the TIF reader. Check your connection and try again.";
const DOWNLOAD_FAILED = "Couldn't download the model. Check your connection and try again.";
const START_FAILED = "The model couldn't start in this browser. Reload the page and try again.";
const MODEL_FAILED = "Something went wrong running the model. Try again, or try another slice.";
const SAMPLES_FAILED = "Couldn't load the test patients. Try reloading the page.";
const DOWNLOADING = "Downloading the model…";
const FINDING_TUMOR = "Finding the tumor…";

const comparison = document.getElementById("comparison");
const plainCanvas = document.getElementById("plain");
const outlinedCanvas = document.getElementById("outlined");
const plainContext = plainCanvas.getContext("2d");
const outlinedContext = outlinedCanvas.getContext("2d", { willReadFrequently: true });
const divider = document.getElementById("divider");
const caption = document.getElementById("caption");
const uploadButton = document.getElementById("upload");
const fileInput = document.getElementById("file");
const patientButtons = [...document.querySelectorAll(".patient")];

let dividerPercent = 50;
let modelSession = null;
const loadedScripts = new Map();

main().catch((error) => {
  console.error(error);
  setStatus(SAMPLES_FAILED);
});

async function main() {
  setUpDivider();
  uploadButton.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", handleUpload);
  const patients = await Promise.all(patientButtons.map(loadPatient));
  patientButtons.forEach((button, i) => button.addEventListener("click", () => showPatient(button, patients[i])));
  const first = patientButtons.findIndex((button) => button.dataset.name === FIRST_PATIENT);
  showPatient(patientButtons[first], patients[first]);
}

async function loadPatient(button) {
  const name = button.dataset.name;
  const [rgba, maskPixels] = await Promise.all([
    fetchBlob(`samples/${name}.png`).then(readPixels),
    fetchBlob(`samples/${name}_mask.png`).then(readPixels),
  ]);
  const thumbnail = button.querySelector("canvas").getContext("2d");
  thumbnail.putImageData(new ImageData(toDisplayGray(rgba), MODEL_SIZE, MODEL_SIZE), 0, 0);
  const mask = Uint8Array.from({ length: MODEL_SIZE * MODEL_SIZE }, (_, i) => (maskPixels[i * 4] > 127 ? 1 : 0));
  return { rgba, mask };
}

function showPatient(button, patient) {
  selectPatient(button);
  showPrediction(patient.rgba, patient.mask);
}

async function handleUpload() {
  const file = fileInput.files[0];
  fileInput.value = ""; // so picking the same file again still counts as a new upload
  if (!file) return;
  setBusy(true);
  try {
    const rgba = await readSlice(file);
    const session = await loadModel();
    setStatus(FINDING_TUMOR);
    await nextPaint();
    const mask = await predictTumor(session, rgba).catch(failWith(MODEL_FAILED));
    selectPatient(null);
    showPrediction(rgba, mask);
  } catch (error) {
    setStatus(error.message);
  } finally {
    setBusy(false);
  }
}

/** Draws the slice in gray on the left of the divider and with the tumor filled and outlined on the right. */
function showPrediction(rgba, mask) {
  const small = document.createElement("canvas");
  small.width = small.height = MODEL_SIZE;
  small.getContext("2d").putImageData(new ImageData(toDisplayGray(rgba), MODEL_SIZE, MODEL_SIZE), 0, 0);
  plainContext.imageSmoothingQuality = "high";
  plainContext.drawImage(small, 0, 0, DISPLAY_SIZE, DISPLAY_SIZE);

  outlinedContext.drawImage(plainCanvas, 0, 0);
  const tumor = enlargeMask(mask);
  const image = outlinedContext.getImageData(0, 0, DISPLAY_SIZE, DISPLAY_SIZE);
  tumor.forEach((isTumor, i) => {
    if (!isTumor) return;
    for (let channel = 0; channel < 3; channel++) {
      const value = image.data[i * 4 + channel];
      image.data[i * 4 + channel] = Math.floor(value * (1 - FILL_OPACITY) + OUTLINE_COLOR[channel] * FILL_OPACITY);
    }
  });
  outlinedContext.putImageData(image, 0, 0);
  const edges = findEdges(tumor, DISPLAY_SIZE);
  outlinedContext.fillStyle = `rgb(${OUTLINE_COLOR.join(" ")} / ${OUTLINE_SOFT_OPACITY})`;
  drawDots(edges, OUTLINE_SOFT_RADIUS);
  outlinedContext.fillStyle = `rgb(${OUTLINE_COLOR.join(" ")})`;
  drawDots(edges, OUTLINE_CORE_RADIUS);

  setDivider(dividerPosition(mask));
  caption.innerHTML = describeTumor(mask);
}

// A dot on every edge pixel of the enlarged tumor; together they make a smooth line.
function drawDots(edges, radius) {
  outlinedContext.beginPath();
  for (const i of edges) {
    const x = (i % DISPLAY_SIZE) + 0.5;
    const y = Math.floor(i / DISPLAY_SIZE) + 0.5;
    outlinedContext.moveTo(x + radius, y);
    outlinedContext.arc(x, y, radius, 0, 2 * Math.PI);
  }
  outlinedContext.fill();
}

function setUpDivider() {
  // Only dragging the line moves it: a click elsewhere on the scan does nothing, as in the Gradio demo.
  divider.addEventListener("pointerdown", (event) => divider.setPointerCapture(event.pointerId));
  divider.addEventListener("pointermove", (event) => {
    if (!divider.hasPointerCapture(event.pointerId)) return;
    const box = comparison.getBoundingClientRect();
    setDivider(((event.clientX - box.left) / box.width) * 100);
  });
  divider.addEventListener("keydown", (event) => {
    const targets = {
      ArrowLeft: dividerPercent - KEY_STEP,
      ArrowDown: dividerPercent - KEY_STEP,
      ArrowRight: dividerPercent + KEY_STEP,
      ArrowUp: dividerPercent + KEY_STEP,
      Home: 0,
      End: 100,
    };
    if (!(event.key in targets)) return;
    event.preventDefault();
    setDivider(targets[event.key]);
  });
}

function setDivider(percent) {
  dividerPercent = Math.min(100, Math.max(0, percent));
  comparison.style.setProperty("--position", `${dividerPercent}%`);
  divider.setAttribute("aria-valuenow", String(Math.round(dividerPercent)));
}

function selectPatient(selected) {
  patientButtons.forEach((button) => button.setAttribute("aria-pressed", String(button === selected)));
}

function setBusy(isBusy) {
  uploadButton.disabled = isBusy;
  patientButtons.forEach((button) => (button.disabled = isBusy));
  comparison.setAttribute("aria-busy", String(isBusy));
}

// Changes the caption only when the words change, so screen readers don't announce the same message twice.
function setStatus(message) {
  if (caption.textContent !== message) caption.textContent = message;
}

async function readSlice(file) {
  const isTiff = /\.tiff?$/i.test(file.name);
  if (isTiff) {
    await loadScript(TIFF_INFLATE)
      .then(() => loadScript(TIFF_READER))
      .catch(failWith(TIFF_READER_FAILED));
  }
  const source = isTiff ? decodeTiff(file) : Promise.resolve(file);
  return source.then(readPixels).catch(failWith(UNREADABLE_FILE));
}

/** Returns the image's pixels at 256x256 RGBA, with its stored values untouched so the model sees what Python would. */
async function readPixels(source) {
  const bitmap = await createImageBitmap(source, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = MODEL_SIZE;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.fillStyle = "#000000"; // transparent parts of a PNG count as black, like an MRI's background
  context.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
  context.drawImage(bitmap, 0, 0, MODEL_SIZE, MODEL_SIZE);
  bitmap.close();
  return context.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
}

// Browsers can't open TIFF files themselves, and the dataset's slices are all TIFFs.
async function decodeTiff(file) {
  const buffer = await file.arrayBuffer();
  const [page] = window.UTIF.decode(buffer);
  window.UTIF.decodeImage(buffer, page);
  return new ImageData(new Uint8ClampedArray(window.UTIF.toRGBA8(page).buffer), page.width, page.height);
}

function loadModel() {
  modelSession ??= createSession().catch((error) => {
    modelSession = null; // let the next upload try again
    throw error;
  });
  return modelSession;
}

async function createSession() {
  const download = new AbortController();
  const [modelBytes] = await Promise.all([downloadModel(download.signal), loadScript(ONNX_RUNTIME)])
    .catch((error) => {
      download.abort(); // a download that can no longer be used would run on in the background
      throw error;
    })
    .catch(failWith(DOWNLOAD_FAILED));
  const { ort } = window;
  ort.env.wasm.wasmPaths = ONNX_RUNTIME_FILES;
  ort.env.wasm.numThreads = 1; // more threads need server headers that GitHub Pages can't send
  setStatus(FINDING_TUMOR);
  await nextPaint();
  // ONNX Runtime remembers a failed start, so only reloading the page gives it another chance.
  return ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] }).catch(failWith(START_FAILED));
}

async function downloadModel(signal) {
  const response = await fetch(MODEL_URL, { signal });
  if (!response.ok) throw new Error(`Model download failed with HTTP ${response.status}`);
  const total = Number(response.headers.get("Content-Length"));
  setStatus(DOWNLOADING);
  // The percentage is hidden from screen readers: the caption is announced on every change, and it changes ~100 times.
  const progress = document.createElement("span");
  progress.setAttribute("aria-hidden", "true");
  caption.append(progress);
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const amount = total ? `${Math.min(100, Math.floor((100 * received) / total))}%` : `${Math.round(received / 1e6)} MB`;
    progress.textContent = ` ${amount}`;
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

async function predictTumor(session, rgba) {
  const input = new window.ort.Tensor("float32", toModelInput(rgba), [1, MODEL_SIZE, MODEL_SIZE, 3]);
  const output = await session.run({ [session.inputNames[0]]: input });
  return toMask(output[session.outputNames[0]].data);
}

async function fetchBlob(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.blob();
}

function loadScript({ src, integrity }) {
  if (!loadedScripts.has(src)) {
    const loading = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = src;
      script.integrity = integrity;
      script.crossOrigin = "anonymous";
      script.onload = resolve;
      script.onerror = () => {
        loadedScripts.delete(src);
        script.remove();
        reject(new Error(`Couldn't load ${src}`));
      };
      document.head.append(script);
    });
    loadedScripts.set(src, loading);
  }
  return loadedScripts.get(src);
}

// The model keeps the page busy while it runs, so let a new caption appear on screen first.
function nextPaint() {
  return new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve)));
}

// Logs the real error for debugging and replaces it with the message visitors see.
function failWith(message) {
  return (error) => {
    console.error(error);
    throw new Error(message);
  };
}
