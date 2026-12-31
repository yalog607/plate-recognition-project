"use strict";

const byId = (id) => document.getElementById(id);
const picker = byId("file");
const video = byId("video");
const preview = byId("preview");
const viewport = byId("viewport");
const scan = byId("recognize");
const modeButtons = [...document.querySelectorAll("[data-mode]")];
const sampleUrl = "/sample.jpg";
const percent = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 1 });
const number = new Intl.NumberFormat("vi-VN");

let mode = "image";
let mediaUrl;
let inputFile;
let cameraStream;
let result;
let selectedPlate = 0;
let version = 0;
let busy = false;

function showNotice(message = "") {
  byId("notice").textContent = message;
  byId("notice").hidden = !message;
}

function status(text, state = "") {
  byId("status").textContent = text;
  byId("status").dataset.state = state;
}

function canScan() {
  if (mode === "image") return !byId("image-frame").hidden;
  return video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
}

function updateButton() {
  scan.disabled = busy || !canScan();
  scan.querySelector("span").textContent = busy
    ? "Đang xử lý…"
    : mode === "image" ? "Chạy nhận dạng" : "Nhận dạng khung hình";
  scan.closest(".result-panel").setAttribute("aria-busy", String(busy));
}

function showFrame(kind, label = "") {
  byId("image-frame").hidden = kind !== "image";
  video.hidden = kind !== "video";
  byId("empty-source").hidden = kind !== "empty";
  byId("frame-label").hidden = !label;
  byId("source-label").textContent = label;
  byId("resume").hidden = kind !== "image" || mode === "image";
}

function resetResult() {
  version += 1;
  busy = false;
  result = null;
  selectedPlate = 0;
  status("Sẵn sàng");
  byId("result-note").textContent = "Chọn nguồn đầu vào rồi chạy nhận dạng.";
  byId("plate-selector").hidden = true;
  renderResult();
}

function stopMedia() {
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  byId("stop-camera").hidden = true;
  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  mediaUrl = undefined;
  inputFile = undefined;
}

function changeMode(next) {
  stopMedia();
  mode = next;
  showNotice();
  resetResult();
  modeButtons.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.mode === mode)));
  const labels = { image: "Chọn ảnh", video: "Chọn video", camera: "Bật camera" };
  byId("choose").querySelector("span").textContent = labels[mode];
  byId("sample").hidden = mode !== "image";
  picker.accept = mode === "video" ? "video/*" : "image/jpeg,image/png,image/webp";
  picker.value = "";
  if (mode === "image") {
    preview.removeAttribute("src");
    byId("empty-title").textContent = "Chọn hoặc kéo thả ảnh";
    byId("empty-description").textContent = "JPG, PNG hoặc WebP · Tối đa 15 MB";
    showFrame("empty");
  } else {
    byId("empty-title").textContent = mode === "video" ? "Chọn hoặc kéo thả video" : "Bật camera để bắt đầu";
    byId("empty-description").textContent = mode === "video"
      ? "Phát hoặc tua video đến khung hình có biển số."
      : "Đưa biển số vào khung hình, sau đó nhấn nhận dạng.";
    showFrame("empty");
  }
  updateButton();
}

function loadFile(file) {
  if (!file) return;
  const next = file.type.startsWith("video/") ? "video" : "image";
  if (next === "image" && !["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    showNotice("Hãy chọn ảnh JPG, PNG, WebP hoặc video MP4/WebM.");
    return;
  }
  if (next === "image" && file.size > 15 * 1024 * 1024) {
    showNotice("Ảnh vượt giới hạn 15 MB.");
    return;
  }
  changeMode(next);
  mediaUrl = URL.createObjectURL(file);
  if (next === "video") {
    video.controls = true;
    video.muted = false;
    video.src = mediaUrl;
    showFrame("video", "VIDEO");
  } else {
    inputFile = file;
    preview.src = mediaUrl;
    showFrame("image", "ẢNH TẢI LÊN");
    updateButton();
  }
}

async function enableCamera() {
  if (cameraStream) return;
  showNotice();
  const current = version;
  const choose = byId("choose");
  choose.disabled = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" } }, audio: false });
    if (version !== current) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    cameraStream = stream;
    video.srcObject = stream;
    video.controls = false;
    video.muted = true;
    showFrame("video", "CAMERA");
    await video.play();
    if (version === current) byId("stop-camera").hidden = false;
  } catch {
    if (version === current) {
      stopMedia();
      showFrame("empty");
      showNotice("Không mở được camera. Kiểm tra quyền truy cập và kết nối thiết bị.");
    }
  } finally {
    choose.disabled = false;
    updateButton();
  }
}

function captureFrame() {
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 1600 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", .93));
}

async function requestRecognition() {
  if (!canScan() || busy) return;
  resetResult();
  showNotice();
  const current = version;
  const source = mode;
  const sourceFile = inputFile;
  const threshold = byId("threshold").value;
  busy = true;
  if (source === "video") video.pause();
  status("Đang xử lý", "busy");
  byId("result-note").textContent = "YOLO đang tìm biển số. Lần đầu chạy có thể lâu hơn.";
  updateButton();
  try {
    let image = sourceFile;
    if (source !== "image") image = await captureFrame();
    else if (!image) {
      const sample = await fetch(sampleUrl);
      if (!sample.ok) throw new Error("Không tải được ảnh mẫu.");
      image = await sample.blob();
    }
    if (!image) throw new Error("Chưa lấy được khung hình.");
    if (current !== version) return;
    const body = new FormData();
    body.append("image", image, sourceFile?.name || "frame.jpg");
    body.append("threshold", threshold);
    const response = await fetch("/api/recognize", { method: "POST", body });
    const data = await response.json();
    if (current !== version) return;
    if (!response.ok) throw new Error(data.error || "Không xử lý được ảnh.");
    result = data;
    preview.src = result.original.image;
    const label = source === "image" ? sourceFile ? "ẢNH TẢI LÊN" : "ẢNH MẪU" : "KHUNG HÌNH ĐÃ CHỤP";
    showFrame("image", label);
    const count = result.plates.length;
    status(count ? `${count} biển số` : "Không phát hiện", count ? "" : "error");
    renderSelector();
    renderResult();
  } catch (error) {
    if (current === version) {
      status("Lỗi xử lý", "error");
      byId("result-note").textContent = error.message || "Không kết nối được với máy chủ nhận dạng.";
    }
  } finally {
    if (current === version) {
      busy = false;
      updateButton();
    }
  }
}

function renderSelector() {
  const selector = byId("plate-selector");
  selector.replaceChildren();
  result.plates.forEach((plate, index) => {
    const button = document.createElement("button");
    button.className = "quiet";
    button.textContent = `Biển ${index + 1}`;
    button.setAttribute("aria-pressed", String(index === selectedPlate));
    button.addEventListener("click", () => {
      selectedPlate = index;
      [...selector.children].forEach((child, item) => child.setAttribute("aria-pressed", String(item === index)));
      renderResult();
    });
    selector.append(button);
  });
  selector.hidden = result.plates.length < 2;
}

function renderBoxes() {
  const boxes = byId("boxes");
  boxes.replaceChildren();
  if (!result || preview.hidden || byId("image-frame").hidden) return;
  const scale = Math.min(preview.clientWidth / result.width, preview.clientHeight / result.height);
  boxes.style.width = `${result.width * scale}px`;
  boxes.style.height = `${result.height * scale}px`;
  result.plates.forEach((plate, index) => {
    const [x1, y1, x2, y2] = plate.bbox;
    const box = document.createElement("div");
    box.className = index === selectedPlate ? "detection selected" : "detection";
    Object.assign(box.style, {
      left: `${x1 * scale}px`, top: `${y1 * scale}px`,
      width: `${(x2 - x1) * scale}px`, height: `${(y2 - y1) * scale}px`,
    });
    if (index === selectedPlate) {
      const label = document.createElement("span");
      label.textContent = `YOLO ${percent.format(plate.detector_confidence)}`;
      box.append(label);
    }
    boxes.append(box);
  });
}

function openStage(stage, index) {
  byId("dialog-title").textContent = stage.name;
  byId("stage-image").src = stage.image;
  byId("stage-image").alt = stage.name;
  const download = byId("download");
  download.href = stage.image;
  download.download = `platelab-buoc-${index + 1}.${stage.image.startsWith("data:image/jpeg") ? "jpg" : "png"}`;
  byId("stage-dialog").showModal();
}

function renderResult() {
  const plate = result?.plates[selectedPlate];
  const showText = (id, text) => { byId(id).textContent = text || "—"; };
  showText("plate-text", plate?.text);
  showText("det-conf", plate && percent.format(plate.detector_confidence));
  showText("ocr-conf", plate?.text && percent.format(plate.ocr_confidence));
  showText("plate-type", plate?.type);
  showText("elapsed", result && `${number.format(result.elapsed_ms)} ms`);
  byId("copy").disabled = !plate?.text;
  if (result) {
    byId("result-note").textContent = plate
      ? plate.text ? plate.ocr_method + " · " + ({
        quad: "Nắn 4 góc", min_area_rect: "Nắn theo hình chữ nhật", fallback_crop: "Dùng ảnh cắt",
      }[plate.warp_method] || plate.warp_method) : "Đã phát hiện biển số nhưng OCR chưa đọc được ký tự."
      : "Thử ảnh rõ hơn hoặc chọn khung hình khác có biển số.";
  }

  const steps = result ? [result.original, result.detected, ...(plate?.steps || [])] : [];
  const strip = byId("steps");
  strip.replaceChildren();
  steps.forEach((stage, index) => {
    const button = document.createElement("button");
    button.className = "step is-revealed";
    const image = new Image();
    image.src = stage.image;
    image.alt = "";
    const caption = document.createElement("span");
    const ordinal = document.createElement("b");
    ordinal.textContent = String(index + 1).padStart(2, "0");
    caption.append(ordinal, document.createTextNode(stage.name));
    button.append(image, caption);
    button.addEventListener("click", () => openStage(stage, index));
    strip.append(button);
  });
  strip.hidden = !steps.length;
  strip.scrollLeft = 0;
  byId("pipeline-empty").hidden = Boolean(steps.length);
  byId("step-count").textContent = steps.length ? `${steps.length} ảnh` : "";
  byId("prev-step").hidden = byId("next-step").hidden = steps.length < 3;

  const glyphs = byId("glyphs");
  glyphs.replaceChildren();
  for (const character of plate?.characters || []) {
    const figure = document.createElement("figure");
    const image = new Image();
    image.src = character.image;
    image.alt = "Ảnh ký tự đã tách";
    const caption = document.createElement("figcaption");
    caption.textContent = character.text || "?";
    figure.append(image, caption);
    glyphs.append(figure);
  }
  byId("characters").hidden = !glyphs.children.length;
  renderBoxes();
}

modeButtons.forEach((button) => button.addEventListener("click", () => {
  if (mode !== button.dataset.mode) changeMode(button.dataset.mode);
}));
byId("choose").addEventListener("click", () => mode === "camera" ? enableCamera() : picker.click());
picker.addEventListener("change", () => loadFile(picker.files[0]));
byId("sample").addEventListener("click", () => {
  changeMode("image");
  preview.src = sampleUrl;
  showFrame("image", "ẢNH MẪU");
  updateButton();
});
viewport.addEventListener("click", () => {
  if (mode !== "camera" && !byId("empty-source").hidden) picker.click();
});
byId("stop-camera").addEventListener("click", () => changeMode("camera"));
byId("resume").addEventListener("click", () => {
  showFrame("video", mode === "video" ? "VIDEO" : "CAMERA");
  if (mode === "camera") video.play().catch(() => showNotice("Không thể tiếp tục phát camera."));
});
viewport.addEventListener("dragover", (event) => {
  event.preventDefault();
  viewport.classList.add("drag");
});
viewport.addEventListener("dragleave", () => viewport.classList.remove("drag"));
viewport.addEventListener("drop", (event) => {
  event.preventDefault();
  viewport.classList.remove("drag");
  loadFile(event.dataTransfer.files[0]);
});
video.addEventListener("loadeddata", updateButton);
video.addEventListener("emptied", updateButton);
video.addEventListener("seeking", () => { scan.disabled = true; });
video.addEventListener("seeked", updateButton);
video.addEventListener("error", () => {
  if (mediaUrl && mode === "video") showNotice("Trình duyệt không phát được video này. Hãy thử MP4 hoặc WebM.");
  updateButton();
});
preview.addEventListener("load", renderBoxes);
new ResizeObserver(renderBoxes).observe(viewport);
scan.addEventListener("click", requestRecognition);
byId("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(result.plates[selectedPlate].text);
    showNotice("Đã sao chép biển số.");
  } catch {
    showNotice("Trình duyệt chưa cho phép sao chép tự động.");
  }
});
byId("prev-step").addEventListener("click", () => byId("steps").scrollBy({ left: -318 }));
byId("next-step").addEventListener("click", () => byId("steps").scrollBy({ left: 318 }));
window.addEventListener("pagehide", () => { if (cameraStream) changeMode("camera"); });
changeMode("image");
