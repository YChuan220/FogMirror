// 鏡頭 + MediaPipe：手掌（擦霧）與臉（觸發五官錯位）
// 送進 Unity 的 FogInput（座標都是鏡頭畫面座標：x 已左右鏡像、y 由上往下 0..1）：
//   OnHand  "x0,y0,x1,y1,...,x20,y20"  手的 21 個關節點（用來擦出手掌形狀）；或 "none"
//   OnFace  "cx,cy,w,h,rex,rey,lex,ley,nx,ny,mx,my"  臉框與右眼、左眼、鼻尖、嘴巴；或 "none"
import { FilesetResolver, HandLandmarker, FaceDetector } from './mediapipe/vision_bundle.mjs';

const bridge = window.FogBridge;
const video = document.getElementById('fm-video');

const WASM_PATH = new URL('./mediapipe/wasm', import.meta.url).href;
const HAND_LOCAL = new URL('./mediapipe/hand_landmarker.task', import.meta.url).href;
const HAND_REMOTE = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const FACE_LOCAL = new URL('./mediapipe/blaze_face_short_range.tflite', import.meta.url).href;
const FACE_REMOTE = 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite';

let hands = null, faces = null;
let lastVideoTime = -1, lastRun = 0, frame = 0;
let handVisible = false, faceVisible = false;
let handSeenAt = 0, handLostAt = performance.now();

function wait(ms) { return new Promise(r => setTimeout(r, ms)); }
const f4 = v => v.toFixed(4);

async function openCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error('no getUserMedia');
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false
  });
  video.srcObject = stream;
  try { await video.play(); } catch (e) { }
  for (let i = 0; i < 200 && !(video.videoWidth > 0); i++) await wait(50);
  if (!(video.videoWidth > 0)) throw new Error('video has no frames');
  window.fmVideoReady = true;
}

async function tryCreate(create, local, remote, label) {
  for (const [path, delegate] of [[local, 'GPU'], [local, 'CPU'], [remote, 'GPU'], [remote, 'CPU']]) {
    try {
      const t = await create(path, delegate);
      console.log('[Fog]', label, 'loaded:', path === local ? 'local' : 'remote', delegate);
      return t;
    } catch (e) { console.warn('[Fog]', label, 'failed:', path, delegate, e); }
  }
  return null;
}

async function loadModels() {
  const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
  hands = await tryCreate((p, d) => HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: p, delegate: d }, runningMode: 'VIDEO', numHands: 1,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5
  }), HAND_LOCAL, HAND_REMOTE, 'hand');
  faces = await tryCreate((p, d) => FaceDetector.createFromOptions(vision, {
    baseOptions: { modelAssetPath: p, delegate: d }, runningMode: 'VIDEO', minDetectionConfidence: 0.5
  }), FACE_LOCAL, FACE_REMOTE, 'face');
}

function processHand(now) {
  const r = hands.detectForVideo(video, now);
  if (r && r.landmarks && r.landmarks.length) {
    const lm = r.landmarks[0];
    // 21 個關節點全部送出（x 鏡像），Unity 用它們拼出手掌與五根手指的形狀
    const parts = [];
    for (let i = 0; i < 21; i++) parts.push(f4(1 - lm[i].x), f4(lm[i].y));
    bridge.send('OnHand', parts.join(','));
    if (!handVisible) handSeenAt = now;
    handVisible = true;
  } else if (handVisible) {
    bridge.send('OnHand', 'none');
    handVisible = false;
    handLostAt = now;
  }
  // 提示：手持續出現就收起來，太久沒看到手就再出現
  if (handVisible && now - handSeenAt > 400) bridge.hint(false);
  if (!handVisible && now - handLostAt > 10000) bridge.hint(true);
}

function processFace(now) {
  const r = faces.detectForVideo(video, now);
  const d = r && r.detections && r.detections.length ? r.detections[0] : null;
  if (d && d.boundingBox && d.keypoints && d.keypoints.length >= 4) {
    const vw = video.videoWidth, vh = video.videoHeight, b = d.boundingBox, k = d.keypoints;
    const cx = 1 - (b.originX + b.width / 2) / vw, cy = (b.originY + b.height / 2) / vh;
    const parts = [cx, cy, b.width / vw, b.height / vh];
    for (let i = 0; i < 4; i++) parts.push(1 - k[i].x, k[i].y);   // 右眼、左眼、鼻尖、嘴巴（鏡像）
    bridge.send('OnFace', parts.map(f4).join(','));
    faceVisible = true;
  } else if (faceVisible) {
    bridge.send('OnFace', 'none');
    faceVisible = false;
  }
}

function loop(now) {
  requestAnimationFrame(loop);
  if (video.readyState < 2 || now - lastRun < 1000 / 30) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  lastRun = now;
  frame++;
  try {
    if (hands) processHand(now);
    // 臉不需要那麼頻繁，每 3 次做一次，省效能
    if (faces && frame % 3 === 0) processFace(now + 0.5);
  } catch (e) { }
}

async function main() {
  const agreed = await bridge.consent;
  if (!agreed) { bridge.setCameraState('declined'); return; }
  try { await openCamera(); }
  catch (e) { console.warn('[Fog] camera unavailable, mouse mode', e); bridge.setCameraState('denied'); return; }
  bridge.setCameraState('camera');
  try { await loadModels(); } catch (e) { console.warn('[Fog] models failed', e); }
  bridge.setCameraState(hands ? 'tracking' : 'nomodel');
  requestAnimationFrame(loop);
}

main();
