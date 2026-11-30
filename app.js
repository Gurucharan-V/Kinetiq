/**
 * Kinetiq - AI Physiotherapy Coach
 * Vanilla JS Application using MediaPipe Tasks Vision PoseLandmarker
 */

import {
  PoseLandmarker,
  FilesetResolver,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// ============================================================================
// One Euro Filter (1€ Filter) & Low-Pass Smoothing
// ============================================================================
class OneEuroFilter {
  constructor(minCutoff = 1.0, beta = 0.007, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = null;
    this.tPrev = null;
  }

  alpha(rate, cutoff) {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    const te = 1.0 / rate;
    return 1.0 / (1.0 + tau / te);
  }

  filter(x, timestamp = performance.now()) {
    if (this.xPrev === null || this.tPrev === null) {
      this.xPrev = x;
      this.dxPrev = 0;
      this.tPrev = timestamp;
      return x;
    }

    let dt = (timestamp - this.tPrev) / 1000.0;
    this.tPrev = timestamp;
    if (dt <= 0 || dt > 1.0) dt = 0.033;
    const rate = 1.0 / dt;

    const dx = (x - this.xPrev) * rate;
    const edx = this.dxPrev + this.alpha(rate, this.dCutoff) * (dx - this.dxPrev);
    this.dxPrev = edx;

    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    const a = this.alpha(rate, cutoff);
    const filteredX = this.xPrev + a * (x - this.xPrev);
    this.xPrev = filteredX;
    return filteredX;
  }

  reset() {
    this.xPrev = null;
    this.dxPrev = null;
    this.tPrev = null;
  }
}

class Landmark3DSmoother {
  constructor() {
    this.filters = [];
  }

  smooth(landmarks, timestamp = performance.now()) {
    if (!landmarks || landmarks.length === 0) return landmarks;
    while (this.filters.length < landmarks.length) {
      this.filters.push({
        x: new OneEuroFilter(1.0, 0.007, 1.0),
        y: new OneEuroFilter(1.0, 0.007, 1.0),
        z: new OneEuroFilter(1.0, 0.007, 1.0)
      });
    }

    return landmarks.map((lm, i) => {
      const f = this.filters[i];
      const vis = lm.visibility !== undefined ? lm.visibility : 1.0;
      if (vis < 0.25) return { ...lm };

      return {
        x: f.x.filter(lm.x, timestamp),
        y: f.y.filter(lm.y, timestamp),
        z: lm.z !== undefined ? f.z.filter(lm.z, timestamp) : 0,
        visibility: lm.visibility
      };
    });
  }

  reset() {
    this.filters.forEach(f => {
      f.x.reset();
      f.y.reset();
      f.z.reset();
    });
  }
}

class LandmarkSmoother {
  constructor(alpha = 0.4) {
    this.alpha = alpha;
    this.prev = null;
  }

  smooth(raw) {
    if (!raw || raw.length === 0) {
      this.prev = null;
      return raw;
    }
    if (!this.prev || this.prev.length !== raw.length) {
      this.prev = raw.map((lm) => ({ ...lm }));
      return this.prev;
    }

    const smoothed = raw.map((lm, i) => {
      const p = this.prev[i];
      const vis = lm.visibility ?? 1;
      if (vis < 0.25) {
        return { ...lm };
      }
      return {
        x: this.alpha * lm.x + (1 - this.alpha) * p.x,
        y: this.alpha * lm.y + (1 - this.alpha) * p.y,
        z: (lm.z !== undefined && p.z !== undefined)
          ? this.alpha * lm.z + (1 - this.alpha) * p.z
          : lm.z,
        visibility: lm.visibility
      };
    });

    this.prev = smoothed;
    return smoothed;
  }

  reset() {
    this.prev = null;
  }
}

// Sample Squat Video URL & Storage Key
const SAMPLE_SQUAT_VIDEO_URL = "https://cdn.jsdelivr.net/gh/namnq/workout-free-videos@v2.0.0/media/video/barbell-back-squat.mp4";
const SESSIONS_STORAGE_KEY = "kinetiq_sessions";

// ============================================================================
// PROTOCOLS CONFIG OBJECT (Requirement 1)
// ============================================================================
const PROTOCOLS = {
  squat: {
    id: "squat",
    name: "Squat Form & Flexion",
    instruction: "Squat Form: Stand sideways, keep full body in frame, bend hips & knees to squat",
    repCounting: true,
    // Target joints: Knees (25, 26) and Hips (23, 24), plus Ankles (27, 28) and Shoulders (11, 12) for torso lean
    targetJointIndices: new Set([23, 24, 25, 26, 27, 28, 11, 12]),
    metrics: [
      { id: "metric-knee-angle", label: "Knee Angle", range: "Goal: 90°", max: 180 },
      { id: "metric-hip-angle", label: "Hip Angle", range: "Goal: 90°", max: 180 },
      { id: "metric-depth", label: "Squat Depth", range: "Target: <100°", max: 180 },
      { id: "metric-knee-valgus", label: "Knee Valgus", range: "Safe: > 0.75", max: 1.5 },
      { id: "metric-torso-lean", label: "Torso Lean", range: "Upright: < 40°", max: 90 }
    ]
  },
  shoulder: {
    id: "shoulder",
    name: "Bilateral Shoulder Abduction",
    instruction: "Shoulder Abduction: Face the camera and raise both arms sideways to shoulder height and back down",
    repCounting: true,
    // Target joints: Shoulders (11, 12) and Elbows (13, 14), plus Wrists (15, 16) and Hips (23, 24)
    targetJointIndices: new Set([11, 12, 13, 14, 15, 16, 23, 24]),
    metrics: [
      { id: "metric-left-abd", label: "Left Abduction", range: "Peak: 90°-180°", max: 180 },
      { id: "metric-right-abd", label: "Right Abduction", range: "Peak: 90°-180°", max: 180 },
      { id: "metric-elbow-straight", label: "Elbow Straightness", range: "Goal: 180°", max: 180 },
      { id: "metric-lr-diff", label: "Left-Right Diff", range: "Goal: < 10°", max: 40 },
      { id: "metric-shoulder-tilt", label: "Shoulder-Line Tilt", range: "Level: < 5°", max: 25 }
    ]
  },
  spine: {
    id: "spine",
    name: "Spine & Posture Alignment",
    instruction: "Spine & Posture: Stand tall facing camera, align ears over shoulders and shoulders over hips",
    repCounting: false,
    // Target joints: Ears (7, 8), Shoulders (11, 12), Hips (23, 24)
    targetJointIndices: new Set([7, 8, 11, 12, 23, 24]),
    metrics: [
      { id: "metric-spine-alignment", label: "Ear-Shoulder-Hip Align", range: "Plumb line: 90°", max: 90 },
      { id: "metric-forward-head", label: "Forward Head Angle", range: "Optimal: < 15°", max: 45 },
      { id: "metric-shoulder-tilt", label: "Shoulder Tilt", range: "Level: < 3°", max: 15 },
      { id: "metric-hip-tilt", label: "Hip-Line Tilt", range: "Level: < 3°", max: 15 },
      { id: "metric-posture-score", label: "Live Posture Score", range: "Target: > 85%", max: 100 }
    ]
  },
  fullbody: {
    id: "fullbody",
    name: "Full-Body Biomechanics",
    instruction: "Full-Body Biomechanics: Move freely, tracking all 33 joint angles and bilateral symmetry",
    repCounting: false,
    // All joints highlighted
    targetJointIndices: new Set([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]),
    metrics: [
      { id: "metric-knees", label: "Knees (L / R)", range: "0°-180°", max: 180, dual: true },
      { id: "metric-hips", label: "Hips (L / R)", range: "0°-180°", max: 180, dual: true },
      { id: "metric-elbows", label: "Elbows (L / R)", range: "0°-180°", max: 180, dual: true },
      { id: "metric-shoulders", label: "Shoulders (L / R)", range: "0°-180°", max: 180, dual: true },
      { id: "metric-symmetry", label: "Global Symmetry", range: "> 90%", max: 100, dual: false }
    ]
  }
};

// ============================================================================
// State Management
// ============================================================================
const state = {
  poseLandmarker: null,
  isModelReady: false,
  isCameraRunning: false,
  isDemoMode: false,
  isVideoSource: false,
  stream: null,
  animFrameId: null,
  activeTab: "live", // "live" | "therapist"
  
  // Vision & Stage options
  showSkeleton: true,
  showAngles: true,
  isMirrored: false,
  showDebug: false,
  activeProtocol: "squat", // "squat" | "shoulder" | "spine" | "fullbody"

  // Performance telemetry
  lastVideoTime: -1,
  fps: 0,
  frameCount: 0,
  lastFpsTimestamp: performance.now(),
  lastInferenceMs: 0,

  // Landmark Smoothers
  landmark2DSmoother: new LandmarkSmoother(0.4),
  landmark3DSmoother: new Landmark3DSmoother(),

  // Angle Smoothers (One Euro Filters for each joint)
  angleFilters: {
    leftKnee: new OneEuroFilter(1.0, 0.007, 1.0),
    rightKnee: new OneEuroFilter(1.0, 0.007, 1.0),
    leftHip: new OneEuroFilter(1.0, 0.007, 1.0),
    rightHip: new OneEuroFilter(1.0, 0.007, 1.0),
    leftElbow: new OneEuroFilter(1.0, 0.007, 1.0),
    rightElbow: new OneEuroFilter(1.0, 0.007, 1.0),
    leftShoulder: new OneEuroFilter(1.0, 0.007, 1.0),
    rightShoulder: new OneEuroFilter(1.0, 0.007, 1.0),
    trunkAngle: new OneEuroFilter(1.0, 0.007, 1.0),
    shoulderTilt: new OneEuroFilter(1.0, 0.007, 1.0),
    hipTilt: new OneEuroFilter(1.0, 0.007, 1.0),
    forwardHead: new OneEuroFilter(1.0, 0.007, 1.0)
  },

  // Raw vs Smoothed telemetry dictionaries
  rawAngles: {},
  smoothedAngles: {},

  // Calibration State
  calibrationActive: false,
  calibrationStartTime: 0,
  calibrationDuration: 3000,
  calibrationSamples: [],
  isCalibrated: false,
  baselineAngles: null,

  // Visibility Gating
  isVisibilityGated: false,
  gatingReason: "",

  // DOM Update Throttling (At most 5 times/sec = 200ms)
  lastDomUpdateTime: 0,
  currentMetricsData: [],
  bufferedBanner: null,

  // Movement & Rep States
  squatPhase: "Standing",
  hasReachedDown: false,
  dominantKneeAngle: 180,
  minKneeAngleInRep: 180,

  abductionPhase: "Lowered",
  hasReachedAbducted: false,
  maxAbductionAngleInRep: 0,

  postureScore: 100,

  // Form Checks & Real-Time Fault Tracking
  activeIssues: [],
  faultedJointIndices: new Set(),
  currentRepIssues: new Set(),
  repHistory: [], // Array of { repNumber, score, minKneeAngle, issues, time, protocol }

  // Reps & Scores
  reps: 0,
  repTarget: 10,
  formScore: 100,
  consecutiveGoodReps: 0,

  // Biomechanical metrics
  metrics: {
    leftKneeAngle: 180,
    rightKneeAngle: 180,
    leftHipAngle: 180,
    rightHipAngle: 180,
    leftElbowAngle: 180,
    rightElbowAngle: 180,
    leftShoulderAngle: 0,
    rightShoulderAngle: 0,
    shoulderTilt: 0,
    hipTilt: 0,
    trunkAngle: 90,
    trunkLeanAngle: 0,
    kneeSeparationRatio: 1.0,
    symmetryScore: 100
  }
};

// ============================================================================
// DOM Elements
// ============================================================================
const elements = {
  // Tabs & Views
  tabBtnLive: document.getElementById("tab-btn-live"),
  tabBtnTherapist: document.getElementById("tab-btn-therapist"),
  viewLiveCoach: document.getElementById("view-live-coach"),
  viewTherapistSummary: document.getElementById("view-therapist-summary"),

  video: document.getElementById("webcam"),
  canvas: document.getElementById("output-canvas"),
  videoWrapper: document.getElementById("video-wrapper"),
  stagePlaceholder: document.getElementById("stage-placeholder"),
  placeholderTitle: document.getElementById("placeholder-title"),
  placeholderDesc: document.getElementById("placeholder-desc"),
  
  btnToggleCam: document.getElementById("btn-toggle-cam"),
  btnCamIcon: document.getElementById("btn-cam-icon"),
  btnCamText: document.getElementById("btn-cam-text"),
  btnStartHero: document.getElementById("btn-start-hero"),
  btnDemoMode: document.getElementById("btn-demo-mode"),
  btnSampleVideo: document.getElementById("btn-sample-video"),
  btnSampleVideoHero: document.getElementById("btn-sample-video-hero"),
  videoFileInput: document.getElementById("video-file-input"),

  // Rep & Phase Elements
  repCardTitle: document.querySelector(".rep-card .card-header h3"),
  repCardSubtitle: document.querySelector(".rep-card .card-header .card-subtitle"),
  hudLargeRepCount: document.getElementById("hud-large-rep-count"),
  hudPhasePill: document.getElementById("hud-phase-pill"),
  hudKneeAngle: document.getElementById("hud-knee-angle"),
  stepStanding: document.getElementById("step-standing"),
  stepDown: document.getElementById("step-down"),
  stepUp: document.getElementById("step-up"),
  repUnit: document.querySelector(".rep-unit"),

  fpsVal: document.getElementById("fps-val"),
  fpsDot: document.getElementById("fps-dot"),
  exerciseSelect: document.getElementById("exercise-select"),
  activeExerciseBadge: document.getElementById("active-exercise-badge"),

  // Protocol Instruction Bar under camera
  protocolInstructionName: document.getElementById("protocol-instruction-name"),
  protocolInstructionText: document.getElementById("protocol-instruction-text"),
  stageOnboardingChipText: document.querySelector("#stage-onboarding-chip .onboarding-text"),

  // Stage controls
  btnToggleMirror: document.getElementById("btn-toggle-mirror"),
  btnToggleSkeleton: document.getElementById("btn-toggle-skeleton"),
  btnToggleAngles: document.getElementById("btn-toggle-angles"),
  btnCalibrate: document.getElementById("btn-calibrate"),
  btnToggleDebug: document.getElementById("btn-toggle-debug"),
  btnCloseDebug: document.getElementById("btn-close-debug"),

  // Calibration Overlay
  calibrationOverlay: document.getElementById("calibration-overlay"),
  calibCountdown: document.getElementById("calib-countdown"),
  calibProgressBar: document.getElementById("calib-progress-bar"),
  baselineStatusVal: document.getElementById("baseline-status-val"),

  // Debug Panel
  debugPanel: document.getElementById("debug-panel"),
  debugTableBody: document.getElementById("debug-table-body"),

  // Colour-Coded Form Warning Banner
  coachBanner: document.getElementById("coach-banner"),
  coachStatusIcon: document.getElementById("coach-status-icon"),
  coachTitle: document.getElementById("coach-title"),
  coachMessage: document.getElementById("coach-message"),
  faultTagPill: document.getElementById("fault-tag-pill"),
  formScoreVal: document.getElementById("form-score-val"),

  // Rep Form History Log (Sidebar)
  repHistoryList: document.getElementById("rep-history-list"),
  avgScoreBadge: document.getElementById("avg-score-badge"),

  // Reps Sidebar
  repCount: document.getElementById("rep-count"),
  repProgressFill: document.getElementById("rep-progress-fill"),
  repTargetLabel: document.getElementById("rep-target-label"),
  repStreakLabel: document.getElementById("rep-streak-label"),

  // Dynamic Protocol Card & Metrics
  protocolCardTitle: document.getElementById("protocol-card-title"),
  protocolCardDesc: document.getElementById("protocol-card-desc"),
  protocolSymmetryBadge: document.getElementById("protocol-symmetry-badge"),
  protocolSymmetryVal: document.getElementById("protocol-symmetry-val"),
  metricsGrid: document.getElementById("metrics-grid"),
  metricShoulderTilt: document.getElementById("metric-shoulder-tilt"),
  metricHipTilt: document.getElementById("metric-hip-tilt"),

  // Diagnostics
  engineStatus: document.getElementById("engine-status"),
  statMode: document.getElementById("stat-mode"),
  statLatency: document.getElementById("stat-latency"),
  statKeypoints: document.getElementById("stat-keypoints"),
  toastContainer: document.getElementById("toast-container"),

  // Therapist Summary View Elements
  btnDownloadCsv: document.getElementById("btn-download-csv"),
  btnSaveCurrentSession: document.getElementById("btn-save-current-session"),
  btnSeedSampleSessions: document.getElementById("btn-seed-sample-sessions"),
  btnClearSessions: document.getElementById("btn-clear-sessions"),
  kpiTotalSessions: document.getElementById("kpi-total-sessions"),
  kpiTotalReps: document.getElementById("kpi-total-reps"),
  kpiAvgScore: document.getElementById("kpi-avg-score"),
  kpiTopFault: document.getElementById("kpi-top-fault"),
  progressChartCanvas: document.getElementById("progress-chart-canvas"),
  chartEmptyMsg: document.getElementById("chart-empty-msg"),
  sessionCountBadge: document.getElementById("session-count-badge"),
  therapistSessionsTbody: document.getElementById("therapist-sessions-tbody"),
  tableEmptyMsg: document.getElementById("table-empty-msg"),
};

const canvasCtx = elements.canvas.getContext("2d");
let drawingUtils = new DrawingUtils(canvasCtx);

// ============================================================================
// MediaPipe Initialization
// ============================================================================
async function initMediaPipePose() {
  try {
    elements.engineStatus.textContent = "Loading WASM...";
    elements.placeholderDesc.textContent = "Loading MediaPipe Tasks Vision WebAssembly & AI models...";

    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    elements.engineStatus.textContent = "Loading Full Model...";
    const FULL_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";

    try {
      state.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: FULL_MODEL_URL,
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.6,
        minPosePresenceConfidence: 0.6,
        minTrackingConfidence: 0.6
      });
      if (elements.statMode) elements.statMode.textContent = "MediaPipe Full (GPU)";
    } catch (gpuErr) {
      console.warn("GPU delegate initialization failed, falling back to CPU:", gpuErr);
      try {
        state.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: FULL_MODEL_URL,
            delegate: "CPU"
          },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.6,
          minPosePresenceConfidence: 0.6,
          minTrackingConfidence: 0.6
        });
        if (elements.statMode) elements.statMode.textContent = "MediaPipe Full (CPU)";
      } catch (cpuErr) {
        console.warn("Full model CPU failed, falling back to Lite model:", cpuErr);
        const LITE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";
        state.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: LITE_MODEL_URL,
            delegate: "CPU"
          },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.6,
          minPosePresenceConfidence: 0.6,
          minTrackingConfidence: 0.6
        });
        if (elements.statMode) elements.statMode.textContent = "MediaPipe Lite (CPU)";
      }
    }

    state.isModelReady = true;
    elements.engineStatus.textContent = "Model Ready";
    elements.engineStatus.classList.add("ready");
    elements.placeholderTitle.textContent = "Ready to Track";
    elements.placeholderDesc.textContent = "AI model loaded. Start webcam or click 'Use Sample Video' to begin movement analysis.";
    showToast("MediaPipe Full Model loaded with 3D biomechanics!");
  } catch (err) {
    console.error("Failed to initialize MediaPipe PoseLandmarker:", err);
    elements.engineStatus.textContent = "Model Error";
    elements.placeholderTitle.textContent = "Initialization Error";
    elements.placeholderDesc.textContent = "Failed to load vision model. Please check network connectivity and refresh.";
    showToast("Model initialization error: " + err.message, "error");
  }
}

// ============================================================================
// Camera & Video Management
// ============================================================================
async function startCamera() {
  if (!state.isModelReady) {
    showToast("Please wait for the AI model to finish loading.", "warn");
    return;
  }

  stopCamera();

  const deniedBox = document.getElementById("camera-denied-box");
  const normalBox = document.getElementById("camera-normal-box");

  try {
    elements.btnCamText.textContent = "Connecting...";
    const constraints = {
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user"
      },
      audio: false
    };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    if (deniedBox) deniedBox.style.display = "none";
    if (normalBox) normalBox.style.display = "block";
    attachStream(stream, false);
    setMirror(true);
  } catch (err) {
    console.warn("Webcam access failed:", err);
    elements.stagePlaceholder.classList.remove("hidden");
    elements.stagePlaceholder.style.display = "flex";
    elements.btnCamText.textContent = "Start Camera";
    elements.btnCamIcon.textContent = "▶";
    elements.btnToggleCam.classList.remove("cam-active");
    elements.fpsDot.classList.remove("active");

    const isDenied = err.name === "NotAllowedError" || err.name === "PermissionDeniedError";
    if (isDenied) {
      if (deniedBox) deniedBox.style.display = "block";
      if (normalBox) normalBox.style.display = "none";
      showToast("Camera access was denied. Please allow camera permissions or test with the sample video.", "warn");
    } else {
      if (deniedBox) deniedBox.style.display = "none";
      if (normalBox) normalBox.style.display = "block";
      elements.placeholderTitle.textContent = "Camera Unavailable";
      elements.placeholderDesc.textContent = (err.name === "NotFoundError" ? "No camera detected on this device. " : (err.message || "") + " ") + "You can test all tracking features using our Sample Video.";
      showToast("Camera device unavailable. You can use the sample video.", "warn");
    }
  }
}

function attachStream(stream, isDemo = false) {
  state.stream = stream;
  state.isDemoMode = isDemo;
  state.isVideoSource = false;
  elements.video.srcObject = stream;

  elements.video.onloadeddata = () => {
    state.isCameraRunning = true;
    state.landmark2DSmoother.reset();
    state.landmark3DSmoother.reset();
    resetAngleFilters();
    elements.stagePlaceholder.classList.add("hidden");
    elements.stagePlaceholder.style.display = "none";
    elements.btnToggleCam.classList.add("cam-active");
    elements.btnCamText.textContent = isDemo ? "Stop Demo" : "Stop Camera";
    elements.btnCamIcon.textContent = "■";
    elements.fpsDot.classList.add("active");

    predictLoop();
  };
}

async function useSampleVideo(videoUrl = SAMPLE_SQUAT_VIDEO_URL) {
  if (!state.isModelReady) {
    showToast("AI model is still loading, please wait...", "warn");
    return;
  }

  stopCamera();
  elements.stagePlaceholder.classList.add("hidden");
  elements.stagePlaceholder.style.display = "none";

  state.isVideoSource = true;
  state.isCameraRunning = true;
  state.landmark2DSmoother.reset();
  state.landmark3DSmoother.reset();
  resetAngleFilters();
  resetSessionCounters();
  setMirror(false);

  elements.stagePlaceholder.classList.add("hidden");
  elements.stagePlaceholder.style.display = "none";
  elements.btnToggleCam.classList.add("cam-active");
  elements.btnCamText.textContent = "Stop Video";
  elements.btnCamIcon.textContent = "■";
  elements.fpsDot.classList.add("active");

  const video = elements.video;
  video.srcObject = null;
  video.crossOrigin = "anonymous";
  video.loop = true;
  video.muted = true;
  video.playsInline = true;
  video.src = videoUrl;

  video.onplay = () => {
    elements.stagePlaceholder.classList.add("hidden");
    elements.stagePlaceholder.style.display = "none";
  };

  try {
    await video.play();
    showToast("Loaded sample video. Real-time protocol analysis active!");
    predictLoop();
  } catch (err) {
    console.warn("Direct sample video playback error, starting synthetic fallback:", err);
    startDemoMode();
  }
}

function stopCamera() {
  state.isCameraRunning = false;
  state.isVideoSource = false;

  if (state.animFrameId) {
    cancelAnimationFrame(state.animFrameId);
    state.animFrameId = null;
  }

  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }

  elements.video.pause();
  elements.video.src = "";
  elements.video.srcObject = null;

  if (state.reps > 0) {
    saveCurrentSession();
  }

  elements.stagePlaceholder.classList.remove("hidden");
  elements.stagePlaceholder.style.display = "flex";
  elements.placeholderTitle.textContent = "Session Paused";
  elements.placeholderDesc.textContent = `Completed ${state.reps} reps. Click Start Camera or Use Sample Video to resume.`;

  elements.btnToggleCam.classList.remove("cam-active");
  elements.btnCamText.textContent = "Start Camera";
  elements.btnCamIcon.textContent = "▶";
  elements.fpsDot.classList.remove("active");
  elements.fpsVal.textContent = "0";

  canvasCtx.clearRect(0, 0, elements.canvas.width, elements.canvas.height);
}

function toggleCamera() {
  if (state.isCameraRunning) {
    stopCamera();
  } else {
    startCamera();
  }
}

function setMirror(mirror) {
  state.isMirrored = mirror;
  elements.videoWrapper.classList.toggle("mirrored", mirror);
  elements.btnToggleMirror.classList.toggle("active", mirror);
}

function resetAngleFilters() {
  for (const key in state.angleFilters) {
    state.angleFilters[key].reset();
  }
}

// Synthetic Demo Mode Fallback
function startDemoMode() {
  if (!state.isModelReady) {
    showToast("AI model is still loading...", "warn");
    return;
  }

  stopCamera();
  elements.stagePlaceholder.classList.add("hidden");
  elements.stagePlaceholder.style.display = "none";

  const demoCanvas = document.createElement("canvas");
  demoCanvas.width = 640;
  demoCanvas.height = 480;
  const dCtx = demoCanvas.getContext("2d");

  const demoImg = new Image();
  demoImg.crossOrigin = "anonymous";
  demoImg.src = "https://storage.googleapis.com/mediapipe-assets/pose.jpg";

  let t = 0;
  function renderDemoFrame() {
    t += 0.04;
    dCtx.fillStyle = "#0c1527";
    dCtx.fillRect(0, 0, demoCanvas.width, demoCanvas.height);

    if (demoImg.complete && demoImg.naturalWidth > 0) {
      const squatFactor = (Math.sin(t) + 1) / 2;
      const yOffset = squatFactor * 25;
      const hScale = 1 - squatFactor * 0.08;

      const imgW = demoCanvas.width * 0.75;
      const imgH = demoCanvas.height * 0.95 * hScale;
      const imgX = (demoCanvas.width - imgW) / 2;
      const imgY = (demoCanvas.height - imgH) / 2 + yOffset;

      dCtx.drawImage(demoImg, imgX, imgY, imgW, imgH);
    } else {
      dCtx.fillStyle = "#e2e8f0";
      dCtx.beginPath();
      dCtx.arc(320, 160, 40, 0, Math.PI * 2);
      dCtx.fill();
    }

    if (state.isDemoMode && state.isCameraRunning) {
      requestAnimationFrame(renderDemoFrame);
    }
  }

  const startStream = () => {
    renderDemoFrame();
    const stream = demoCanvas.captureStream(30);
    attachStream(stream, true);
  };

  if (demoImg.complete && demoImg.naturalWidth > 0) {
    startStream();
  } else {
    demoImg.onload = startStream;
    demoImg.onerror = startStream;
  }
}

// ============================================================================
// 3D Angle & Geometry Math
// ============================================================================
function calculate3DAngle(a, b, c) {
  if (!a || !b || !c) return 180;

  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v1z = (a.z ?? 0) - (b.z ?? 0);

  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const v2z = (c.z ?? 0) - (b.z ?? 0);

  const mag1 = Math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
  const mag2 = Math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z);

  if (mag1 < 1e-7 || mag2 < 1e-7) return 180;

  const dot = v1x * v2x + v1y * v2y + v1z * v2z;
  let cosTheta = dot / (mag1 * mag2);
  cosTheta = Math.max(-1.0, Math.min(1.0, cosTheta));

  const radians = Math.acos(cosTheta);
  return (radians * 180.0) / Math.PI;
}

function calculateAbductionAngle(shoulder, hip, elbow) {
  if (!shoulder || !hip || !elbow) return 0;
  const vTorsoX = hip.x - shoulder.x;
  const vTorsoY = hip.y - shoulder.y;
  const vTorsoZ = (hip.z ?? 0) - (shoulder.z ?? 0);

  const vArmX = elbow.x - shoulder.x;
  const vArmY = elbow.y - shoulder.y;
  const vArmZ = (elbow.z ?? 0) - (shoulder.z ?? 0);

  const magTorso = Math.sqrt(vTorsoX * vTorsoX + vTorsoY * vTorsoY + vTorsoZ * vTorsoZ);
  const magArm = Math.sqrt(vArmX * vArmX + vArmY * vArmY + vArmZ * vArmZ);

  if (magTorso < 1e-7 || magArm < 1e-7) return 0;

  let cosTheta = (vTorsoX * vArmX + vTorsoY * vArmY + vTorsoZ * vArmZ) / (magTorso * magArm);
  cosTheta = Math.max(-1.0, Math.min(1.0, cosTheta));
  return (Math.acos(cosTheta) * 180.0) / Math.PI;
}

function calculate2DTiltFromHorizontal(p1, p2, width, height) {
  if (!p1 || !p2) return 0;
  const dx = (p2.x - p1.x) * width;
  const dy = (p2.y - p1.y) * height;
  let deg = Math.abs((Math.atan2(dy, dx) * 180.0) / Math.PI);
  if (deg > 90) deg = Math.abs(180 - deg);
  return Math.round(deg);
}

function calculateSymmetry(leftVal, rightVal) {
  if (isNaN(leftVal) || isNaN(rightVal)) return 100;
  const maxVal = Math.max(leftVal, rightVal);
  if (maxVal < 1e-4) return 100;
  const diff = Math.abs(leftVal - rightVal);
  const sym = 100 - (diff / maxVal) * 100;
  return Math.max(0, Math.min(100, Math.round(sym)));
}

// ============================================================================
// Canvas Size & DOM Update Utilities (Anti-Jitter / Anti-Layout-Shift)
// ============================================================================
function syncCanvasSize() {
  const video = elements.video;
  const canvas = elements.canvas;
  if (!video || !canvas) return;
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (vw > 0 && vh > 0) {
    if (canvas.width !== vw || canvas.height !== vh) {
      canvas.width = vw;
      canvas.height = vh;
    }
  }
}

function setTextIfChanged(elem, val) {
  if (elem && elem.textContent !== String(val)) {
    elem.textContent = String(val);
  }
}

function setWidthIfChanged(elem, widthPct) {
  if (elem && elem.style.width !== widthPct) {
    elem.style.width = widthPct;
  }
}

function setClassIfChanged(elem, className) {
  if (elem && elem.className !== className) {
    elem.className = className;
  }
}

function updateStatsPanelDom() {
  // 1. Tilt angles
  if (elements.metricShoulderTilt) {
    setTextIfChanged(elements.metricShoulderTilt, `${state.metrics.shoulderTilt}°`);
  }
  if (elements.metricHipTilt) {
    setTextIfChanged(elements.metricHipTilt, `${state.metrics.hipTilt}°`);
  }

  // 2. Protocol Symmetry Value
  if (elements.protocolSymmetryVal) {
    setTextIfChanged(elements.protocolSymmetryVal, `${state.metrics.symmetryScore}%`);
  }

  // 3. Form Score
  if (elements.formScoreVal) {
    setTextIfChanged(elements.formScoreVal, String(state.formScore));
  }

  // 4. Protocol-specific HUD and counts
  const proto = state.activeProtocol;
  if (proto === "squat") {
    setTextIfChanged(elements.repCount, String(state.reps));
    setTextIfChanged(elements.hudLargeRepCount, String(state.reps));
    setWidthIfChanged(elements.repProgressFill, `${Math.min(100, (state.reps / state.repTarget) * 100)}%`);
    setTextIfChanged(elements.hudKneeAngle, `${state.dominantKneeAngle}°`);
    updateSquatHud(state.dominantKneeAngle);
  } else if (proto === "shoulder") {
    setTextIfChanged(elements.repCount, String(state.reps));
    setWidthIfChanged(elements.repProgressFill, `${Math.min(100, (state.reps / state.repTarget) * 100)}%`);
  } else if (proto === "spine") {
    setTextIfChanged(elements.repCount, `${state.postureScore}%`);
    setWidthIfChanged(elements.repProgressFill, `${state.postureScore}%`);
    setTextIfChanged(elements.hudKneeAngle, `${state.postureScore}%`);
  } else if (proto === "fullbody") {
    setTextIfChanged(elements.repCount, `${state.metrics.symmetryScore}%`);
    setWidthIfChanged(elements.repProgressFill, `${state.metrics.symmetryScore}%`);
  }

  // 5. Warning / Status Banner (Fixed height, Line-clamp 2, Single most important issue)
  if (state.bufferedBanner && elements.coachBanner) {
    const b = state.bufferedBanner;
    setClassIfChanged(elements.coachBanner, b.className);
    if (elements.coachStatusIcon) setTextIfChanged(elements.coachStatusIcon, b.icon);
    if (elements.coachTitle) setTextIfChanged(elements.coachTitle, b.title);
    if (elements.coachMessage) setTextIfChanged(elements.coachMessage, b.message);
    if (elements.faultTagPill) {
      if (b.tag) {
        if (elements.faultTagPill.style.display !== "inline-block") {
          elements.faultTagPill.style.display = "inline-block";
        }
        setTextIfChanged(elements.faultTagPill, b.tag);
      } else {
        if (elements.faultTagPill.style.display !== "none") {
          elements.faultTagPill.style.display = "none";
        }
      }
    }
  }

  // 6. Metrics Grid items
  if (elements.metricsGrid && state.currentMetricsData && state.currentMetricsData.length > 0) {
    const items = elements.metricsGrid.querySelectorAll(".metric-item");
    const list = state.currentMetricsData;
    if (items.length === list.length) {
      for (let i = 0; i < list.length; i++) {
        const itemElem = items[i];
        const data = list[i];
        const valElem = itemElem.querySelector(".metric-value");
        const fillElem = itemElem.querySelector(".meter-fill");

        if (valElem) {
          setTextIfChanged(valElem, data.val);
          const isGated = typeof data.val === "string" && data.val.includes("Move fully into frame");
          const isDual = typeof data.val === "string" && data.val.includes(" / ");

          if (valElem.classList.contains("metric-gated") !== isGated) {
            valElem.classList.toggle("metric-gated", isGated);
          }
          if (valElem.classList.contains("metric-dual") !== isDual) {
            valElem.classList.toggle("metric-dual", isDual);
          }
          if (itemElem.classList.contains("is-gated") !== isGated) {
            itemElem.classList.toggle("is-gated", isGated);
          }
          if (itemElem.classList.contains("is-dual") !== isDual) {
            itemElem.classList.toggle("is-dual", isDual);
          }
        }
        if (fillElem) {
          const targetPct = `${Math.max(0, Math.min(100, data.pct ?? 0))}%`;
          setWidthIfChanged(fillElem, targetPct);
        }
      }
    }
  }
}

// ============================================================================
// Real-Time Inference Loop & Protocol Analysis Routing (Requirement 3, 4, 5)
// ============================================================================
function predictLoop() {
  if (!state.isCameraRunning || !state.poseLandmarker) return;

  const video = elements.video;
  const canvas = elements.canvas;

  if (video.videoWidth > 0 && video.videoHeight > 0) {
    // Set canvas size once from video size, not every frame (Requirement 5)
    if (canvas.width === 0 || canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      syncCanvasSize();
    }

    const now = performance.now();

    if (video.currentTime !== state.lastVideoTime) {
      state.lastVideoTime = video.currentTime;

      const poseResults = state.poseLandmarker.detectForVideo(video, now);
      const inferenceDuration = performance.now() - now;
      state.lastInferenceMs = inferenceDuration;

      canvasCtx.clearRect(0, 0, canvas.width, canvas.height);

      if (poseResults && poseResults.landmarks && poseResults.landmarks.length > 0) {
        const rawLandmarks2D = poseResults.landmarks[0];
        const rawLandmarks3D = (poseResults.worldLandmarks && poseResults.worldLandmarks.length > 0)
          ? poseResults.worldLandmarks[0]
          : rawLandmarks2D;

        const smoothedLandmarks2D = state.landmark2DSmoother.smooth(rawLandmarks2D);
        const smoothedLandmarks3D = state.landmark3DSmoother.smooth(rawLandmarks3D, now);

        // Execute ONLY the functions for the active protocol (Requirement 3)
        routeActiveProtocolAnalysis(rawLandmarks2D, smoothedLandmarks2D, rawLandmarks3D, smoothedLandmarks3D, canvas.width, canvas.height, now);

        // Highlight ONLY active protocol joints in skeleton overlay (Requirement 5)
        if (state.showSkeleton) {
          drawCustomSkeleton(canvasCtx, smoothedLandmarks2D, canvas.width, canvas.height);
        }

        // Calibration Step
        if (state.calibrationActive) {
          updateCalibrationProgress(now);
        }
      } else {
        state.isVisibilityGated = true;
        showGatedWarning("Move fully into frame. Please stand where your body is visible.");
      }

      // Requirement 4: Update stats panel at most 5 times/sec (200ms) only when values change
      if (now - state.lastDomUpdateTime >= 200) {
        state.lastDomUpdateTime = now;
        updateStatsPanelDom();
        if (state.showDebug) renderDebugTable();
        setTextIfChanged(elements.statLatency, `${Math.round(inferenceDuration)} ms`);
        setTextIfChanged(elements.statKeypoints, poseResults?.landmarks?.length > 0 ? `${poseResults.landmarks[0].length} / 33` : "0 / 33");
      }

      updateFpsMetrics();
    }
  }

  state.animFrameId = requestAnimationFrame(predictLoop);
}

// ============================================================================
// Protocol Analysis Routing (Requirement 3)
// Calls ONLY the dedicated function for the active protocol
// ============================================================================
function routeActiveProtocolAnalysis(raw2D, smooth2D, raw3D, smooth3D, width, height, timestamp) {
  const isMirrored = state.isMirrored;
  const idxLShoulder = isMirrored ? 12 : 11;
  const idxRShoulder = isMirrored ? 11 : 12;
  const idxLElbow    = isMirrored ? 14 : 13;
  const idxRElbow    = isMirrored ? 13 : 14;
  const idxLWrist    = isMirrored ? 16 : 15;
  const idxRWrist    = isMirrored ? 15 : 16;
  const idxLHip      = isMirrored ? 24 : 23;
  const idxRHip      = isMirrored ? 23 : 24;
  const idxLKnee     = isMirrored ? 26 : 25;
  const idxRKnee     = isMirrored ? 25 : 26;
  const idxLAnkle    = isMirrored ? 28 : 27;
  const idxRAnkle    = isMirrored ? 27 : 28;
  const idxLEar      = isMirrored ? 8  : 7;
  const idxREar      = isMirrored ? 7  : 8;

  const getVis = (idx) => (raw2D[idx] && raw2D[idx].visibility !== undefined) ? raw2D[idx].visibility : 1.0;

  const visLShoulder = getVis(idxLShoulder);
  const visRShoulder = getVis(idxRShoulder);
  const visLElbow = getVis(idxLElbow);
  const visRElbow = getVis(idxRElbow);
  const visLWrist = getVis(idxLWrist);
  const visRWrist = getVis(idxRWrist);
  const visLHip = getVis(idxLHip);
  const visRHip = getVis(idxRHip);
  const visLKnee = getVis(idxLKnee);
  const visRKnee = getVis(idxRKnee);
  const visLAnkle = getVis(idxLAnkle);
  const visRAnkle = getVis(idxRAnkle);

  const isLeftLegVisible = visLHip >= 0.6 && visLKnee >= 0.6 && visLAnkle >= 0.6;
  const isRightLegVisible = visRHip >= 0.6 && visRKnee >= 0.6 && visRAnkle >= 0.6;
  const isLeftArmVisible = visLShoulder >= 0.6 && visLElbow >= 0.6 && visLWrist >= 0.6;
  const isRightArmVisible = visRShoulder >= 0.6 && visRElbow >= 0.6 && visRWrist >= 0.6;
  const isTorsoVisible = visLShoulder >= 0.6 && visRShoulder >= 0.6 && visLHip >= 0.6 && visRHip >= 0.6;

  // Compute common angles needed across protocols
  const f = state.angleFilters;
  const rawLKnee = calculate3DAngle(raw3D[idxLHip], raw3D[idxLKnee], raw3D[idxLAnkle]);
  const rawRKnee = calculate3DAngle(raw3D[idxRHip], raw3D[idxRKnee], raw3D[idxRAnkle]);
  const rawLHip = calculate3DAngle(raw3D[idxLShoulder], raw3D[idxLHip], raw3D[idxLKnee]);
  const rawRHip = calculate3DAngle(raw3D[idxRShoulder], raw3D[idxRHip], raw3D[idxRKnee]);
  const rawLElbow = calculate3DAngle(raw3D[idxLShoulder], raw3D[idxLElbow], raw3D[idxLWrist]);
  const rawRElbow = calculate3DAngle(raw3D[idxRShoulder], raw3D[idxRElbow], raw3D[idxRWrist]);
  const rawLShoulder = calculateAbductionAngle(raw3D[idxLShoulder], raw3D[idxLHip], raw3D[idxLElbow]);
  const rawRShoulder = calculateAbductionAngle(raw3D[idxRShoulder], raw3D[idxRHip], raw3D[idxRElbow]);

  const rawShoulderTilt = calculate2DTiltFromHorizontal(raw2D[idxLShoulder], raw2D[idxRShoulder], width, height);
  const rawHipTilt = calculate2DTiltFromHorizontal(raw2D[idxLHip], raw2D[idxRHip], width, height);

  const midShoulderY = (raw2D[idxLShoulder].y + raw2D[idxRShoulder].y) / 2;
  const midShoulderX = (raw2D[idxLShoulder].x + raw2D[idxRShoulder].x) / 2;
  const midHipY = (raw2D[idxLHip].y + raw2D[idxRHip].y) / 2;
  const midHipX = (raw2D[idxLHip].x + raw2D[idxRHip].x) / 2;
  const rawTrunkAngle = Math.round(Math.abs((Math.atan2(midShoulderY - midHipY, midShoulderX - midHipX) * 180) / Math.PI));

  const dxLean = Math.abs(midShoulderX - midHipX) * width;
  const dyLean = Math.abs(midHipY - midShoulderY) * height;
  const trunkLeanAngle = Math.round((Math.atan2(dxLean, dyLean) * 180) / Math.PI);

  state.rawAngles = {
    leftKnee: Math.round(rawLKnee),
    rightKnee: Math.round(rawRKnee),
    leftHip: Math.round(rawLHip),
    rightHip: Math.round(rawRHip),
    leftElbow: Math.round(rawLElbow),
    rightElbow: Math.round(rawRElbow),
    leftShoulder: Math.round(rawLShoulder),
    rightShoulder: Math.round(rawRShoulder),
    trunkAngle: rawTrunkAngle,
    shoulderTilt: rawShoulderTilt,
    hipTilt: rawHipTilt
  };

  state.smoothedAngles = {
    leftKnee: Math.round(f.leftKnee.filter(rawLKnee, timestamp)),
    rightKnee: Math.round(f.rightKnee.filter(rawRKnee, timestamp)),
    leftHip: Math.round(f.leftHip.filter(rawLHip, timestamp)),
    rightHip: Math.round(f.rightHip.filter(rawRHip, timestamp)),
    leftElbow: Math.round(f.leftElbow.filter(rawLElbow, timestamp)),
    rightElbow: Math.round(f.rightElbow.filter(rawRElbow, timestamp)),
    leftShoulder: Math.round(f.leftShoulder.filter(rawLShoulder, timestamp)),
    rightShoulder: Math.round(f.rightShoulder.filter(rawRShoulder, timestamp)),
    trunkAngle: Math.round(f.trunkAngle.filter(rawTrunkAngle, timestamp)),
    shoulderTilt: Math.round(f.shoulderTilt.filter(rawShoulderTilt, timestamp)),
    hipTilt: Math.round(f.hipTilt.filter(rawHipTilt, timestamp))
  };

  state.metrics.leftKneeAngle = state.smoothedAngles.leftKnee;
  state.metrics.rightKneeAngle = state.smoothedAngles.rightKnee;
  state.metrics.leftHipAngle = state.smoothedAngles.leftHip;
  state.metrics.rightHipAngle = state.smoothedAngles.rightHip;
  state.metrics.leftElbowAngle = state.smoothedAngles.leftElbow;
  state.metrics.rightElbowAngle = state.smoothedAngles.rightElbow;
  state.metrics.leftShoulderAngle = state.smoothedAngles.leftShoulder;
  state.metrics.rightShoulderAngle = state.smoothedAngles.rightShoulder;
  state.metrics.trunkAngle = state.smoothedAngles.trunkAngle;
  state.metrics.trunkLeanAngle = trunkLeanAngle;
  state.metrics.shoulderTilt = state.smoothedAngles.shoulderTilt;
  state.metrics.hipTilt = state.smoothedAngles.hipTilt;

  // Draw angle badges on active joints
  if (state.showAngles) {
    const proto = PROTOCOLS[state.activeProtocol];
    if (proto.targetJointIndices.has(idxLKnee) && isLeftLegVisible) {
      drawAngleBadge(canvasCtx, state.metrics.leftKneeAngle, smooth2D[idxLKnee].x * width, smooth2D[idxLKnee].y * height);
    }
    if (proto.targetJointIndices.has(idxRKnee) && isRightLegVisible) {
      drawAngleBadge(canvasCtx, state.metrics.rightKneeAngle, smooth2D[idxRKnee].x * width, smooth2D[idxRKnee].y * height);
    }
    if (proto.targetJointIndices.has(idxLElbow) && isLeftArmVisible) {
      drawAngleBadge(canvasCtx, state.metrics.leftElbowAngle, smooth2D[idxLElbow].x * width, smooth2D[idxLElbow].y * height);
    }
    if (proto.targetJointIndices.has(idxRElbow) && isRightArmVisible) {
      drawAngleBadge(canvasCtx, state.metrics.rightElbowAngle, smooth2D[idxRElbow].x * width, smooth2D[idxRElbow].y * height);
    }
  }

  // Active protocol dispatch
  const active = state.activeProtocol;
  if (active === "squat") {
    analyzeSquat(raw2D, smooth2D, isLeftLegVisible, isRightLegVisible, isTorsoVisible, trunkLeanAngle, width);
  } else if (active === "shoulder") {
    analyzeShoulder(raw2D, smooth2D, isLeftArmVisible, isRightArmVisible, isTorsoVisible);
  } else if (active === "spine") {
    analyzeSpine(raw2D, smooth2D, isTorsoVisible, idxLEar, idxREar, idxLShoulder, idxRShoulder, idxLHip, idxRHip, width, height);
  } else if (active === "fullbody") {
    analyzeFullBody(isLeftLegVisible, isRightLegVisible, isLeftArmVisible, isRightArmVisible);
  }
}

// ============================================================================
// Protocol 1: Squat Form & Flexion (Knees and Hips)
// ============================================================================
function analyzeSquat(raw2D, smooth2D, isLeftLegVisible, isRightLegVisible, isTorsoVisible, trunkLeanAngle, width) {
  const kneeSym = calculateSymmetry(state.metrics.leftKneeAngle, state.metrics.rightKneeAngle);
  const hipSym = calculateSymmetry(state.metrics.leftHipAngle, state.metrics.rightHipAngle);
  const symmetry = Math.round((kneeSym + hipSym) / 2);
  state.metrics.symmetryScore = symmetry;

  const isGated = !isLeftLegVisible && !isRightLegVisible;
  state.isVisibilityGated = isGated;

  if (isGated) {
    state.gatingReason = "Move fully into frame";
    showGatedWarning("Move fully into frame: Lower body obscured. Keep hips, knees, and ankles visible.");
    renderProtocolMetricsLive([
      { label: "Knee Angle", val: "Move fully into frame", range: "Goal: 90°", pct: 0 },
      { label: "Hip Angle", val: "Move fully into frame", range: "Goal: 90°", pct: 0 },
      { label: "Squat Depth", val: "--", range: "Target: <100°", pct: 0 },
      { label: "Knee Valgus", val: "--", range: "Safe: > 0.75", pct: 0 },
      { label: "Torso Lean", val: isTorsoVisible ? `${trunkLeanAngle}°` : "Move fully into frame", range: "Upright: < 40°", pct: 0 }
    ]);
    return;
  }

  let activeKnee = state.metrics.leftKneeAngle;
  let activeHip = state.metrics.leftHipAngle;
  if (isLeftLegVisible && isRightLegVisible) {
    activeKnee = Math.round((state.metrics.leftKneeAngle + state.metrics.rightKneeAngle) / 2);
    activeHip = Math.round((state.metrics.leftHipAngle + state.metrics.rightHipAngle) / 2);
  } else if (isRightLegVisible) {
    activeKnee = state.metrics.rightKneeAngle;
    activeHip = state.metrics.rightHipAngle;
  }
  state.dominantKneeAngle = activeKnee;

  const faultedJoints = new Set();
  const currentIssues = [];

  if (state.squatPhase === "Going down" || state.squatPhase === "Up") {
    state.minKneeAngleInRep = Math.min(state.minKneeAngleInRep, activeKnee);
  }

  // Form check: Knee Valgus (caving inward)
  if (isLeftLegVisible && isRightLegVisible) {
    const lKnee = smooth2D[25];
    const rKnee = smooth2D[26];
    const lAnkle = smooth2D[27];
    const rAnkle = smooth2D[28];
    const lHip = smooth2D[23];
    const rHip = smooth2D[24];

    if (lKnee && rKnee && lAnkle && rAnkle) {
      const kneeDist = Math.abs(rKnee.x - lKnee.x) * width;
      const ankleDist = Math.abs(rAnkle.x - lAnkle.x) * width;
      const hipDist = (lHip && rHip) ? Math.abs(rHip.x - lHip.x) * width : 40;
      const baseDist = ankleDist > 30 ? ankleDist : hipDist;
      const separationRatio = baseDist > 0 ? (kneeDist / baseDist) : 1.0;
      state.metrics.kneeSeparationRatio = separationRatio;

      if (activeKnee < 145 && separationRatio < 0.72) {
        currentIssues.push("Knees caving inward");
        faultedJointIndicesAdd(faultedJoints, [25, 26]);
        state.currentRepIssues.add("Knees caving inward");
      }
    }
  }

  // Form check: Torso leaning too far forward
  if (activeKnee < 155 && trunkLeanAngle > 42) {
    currentIssues.push("Torso leaning too far forward");
    faultedJointIndicesAdd(faultedJoints, [11, 12, 23, 24]);
    state.currentRepIssues.add("Torso leaning too far forward");
  }

  // Form check: Not reaching depth
  if (state.squatPhase === "Up" && state.minKneeAngleInRep > 100) {
    currentIssues.push("Not reaching enough depth");
    faultedJointIndicesAdd(faultedJoints, [23, 24, 25, 26]);
    state.currentRepIssues.add("Not reaching enough depth");
  }

  state.activeIssues = currentIssues;
  state.faultedJointIndices = faultedJoints;

  updateSquatStateMachine(activeKnee);
  updateFormWarningBanner();

  const depthVal = state.minKneeAngleInRep < 180 ? `${Math.round(state.minKneeAngleInRep)}°` : `${activeKnee}°`;
  const valgusVal = state.metrics.kneeSeparationRatio ? state.metrics.kneeSeparationRatio.toFixed(2) : "1.00";

  renderProtocolMetricsLive([
    { label: "Knee Angle", val: `${activeKnee}°`, range: "Goal: 90°", pct: Math.min(100, (activeKnee / 180) * 100) },
    { label: "Hip Angle", val: `${activeHip}°`, range: "Goal: 90°", pct: Math.min(100, (activeHip / 180) * 100) },
    { label: "Squat Depth", val: depthVal, range: "Target: <100°", pct: Math.min(100, (state.minKneeAngleInRep / 180) * 100) },
    { label: "Knee Valgus", val: valgusVal, range: "Safe: > 0.75", pct: Math.min(100, state.metrics.kneeSeparationRatio * 100) },
    { label: "Torso Lean", val: `${trunkLeanAngle}°`, range: "Upright: < 40°", pct: Math.min(100, (trunkLeanAngle / 70) * 100) }
  ]);
}

// ============================================================================
// Protocol 2: Bilateral Shoulder Abduction (Shoulders and Elbows)
// ============================================================================
function analyzeShoulder(raw2D, smooth2D, isLeftArmVisible, isRightArmVisible, isTorsoVisible) {
  const abdSym = calculateSymmetry(state.metrics.leftShoulderAngle, state.metrics.rightShoulderAngle);
  const elbowSym = calculateSymmetry(state.metrics.leftElbowAngle, state.metrics.rightElbowAngle);
  const symmetry = Math.round((abdSym + elbowSym) / 2);
  state.metrics.symmetryScore = symmetry;

  const isGated = !isLeftArmVisible || !isRightArmVisible;
  state.isVisibilityGated = isGated;

  if (isGated) {
    state.gatingReason = "Move fully into frame";
    showGatedWarning("Move fully into frame: Both arms and shoulders must be clearly visible for abduction tracking.");
    renderProtocolMetricsLive([
      { label: "Left Abduction", val: isLeftArmVisible ? `${state.metrics.leftShoulderAngle}°` : "Move fully into frame", range: "Peak: 90°-180°", pct: 0 },
      { label: "Right Abduction", val: isRightArmVisible ? `${state.metrics.rightShoulderAngle}°` : "Move fully into frame", range: "Peak: 90°-180°", pct: 0 },
      { label: "Elbow Straightness", val: isLeftArmVisible ? `${state.metrics.leftElbowAngle}°` : "Move fully into frame", range: "Goal: 180°", pct: 0 },
      { label: "Left-Right Diff", val: "--", range: "Goal: < 10°", pct: 0 },
      { label: "Shoulder-Line Tilt", val: `${state.metrics.shoulderTilt}°`, range: "Level: < 5°", pct: 0 }
    ]);
    return;
  }

  const leftAbd = state.metrics.leftShoulderAngle;
  const rightAbd = state.metrics.rightShoulderAngle;
  const avgAbd = Math.round((leftAbd + rightAbd) / 2);
  const diffAbd = Math.abs(leftAbd - rightAbd);
  const avgElbow = Math.round((state.metrics.leftElbowAngle + state.metrics.rightElbowAngle) / 2);

  const currentIssues = [];
  const faultedJoints = new Set();

  if (avgAbd > 45 && diffAbd > 15) {
    currentIssues.push("Asymmetrical arm height");
    faultedJointIndicesAdd(faultedJoints, [11, 12]);
    state.currentRepIssues.add("Asymmetrical arm height");
  }
  if (avgAbd > 45 && (state.metrics.leftElbowAngle < 150 || state.metrics.rightElbowAngle < 150)) {
    currentIssues.push("Bent elbows during raise");
    faultedJointIndicesAdd(faultedJoints, [13, 14]);
    state.currentRepIssues.add("Bent elbows during raise");
  }
  if (state.metrics.shoulderTilt > 8) {
    currentIssues.push("Shoulder hiking / uneven tilt");
    faultedJointIndicesAdd(faultedJoints, [11, 12]);
    state.currentRepIssues.add("Shoulder hiking");
  }

  state.activeIssues = currentIssues;
  state.faultedJointIndices = faultedJoints;

  // Shoulder Abduction Rep State Machine (Both arms up and back down)
  updateShoulderAbductionStateMachine(avgAbd);
  updateShoulderWarningBanner(avgAbd);

  renderProtocolMetricsLive([
    { label: "Left Abduction", val: `${leftAbd}°`, range: "Peak: 90°-180°", pct: Math.min(100, (leftAbd / 180) * 100) },
    { label: "Right Abduction", val: `${rightAbd}°`, range: "Peak: 90°-180°", pct: Math.min(100, (rightAbd / 180) * 100) },
    { label: "Elbow Straightness", val: `${avgElbow}°`, range: "Goal: 180°", pct: Math.min(100, (avgElbow / 180) * 100) },
    { label: "Left-Right Diff", val: `${diffAbd}°`, range: "Goal: < 10°", pct: Math.min(100, (diffAbd / 40) * 100) },
    { label: "Shoulder-Line Tilt", val: `${state.metrics.shoulderTilt}°`, range: "Level: < 5°", pct: Math.min(100, (state.metrics.shoulderTilt / 25) * 100) }
  ]);
}

function updateShoulderAbductionStateMachine(avgAbd) {
  if (elements.hudKneeAngle) {
    elements.hudKneeAngle.textContent = `${avgAbd}°`;
  }

  // Sequence: Lowered (<35°) -> Raising (35°-85°) -> Abducted (>85°) -> Lowered (<35°) = +1 Rep
  if (state.abductionPhase === "Lowered") {
    if (avgAbd >= 35 && avgAbd < 85) {
      state.abductionPhase = "Raising";
      state.hasReachedAbducted = false;
      state.maxAbductionAngleInRep = avgAbd;
      state.currentRepIssues.clear();
    } else if (avgAbd >= 85) {
      state.abductionPhase = "Abducted";
      state.hasReachedAbducted = true;
      state.maxAbductionAngleInRep = avgAbd;
    }
  } else if (state.abductionPhase === "Raising") {
    state.maxAbductionAngleInRep = Math.max(state.maxAbductionAngleInRep, avgAbd);
    if (avgAbd >= 85) {
      state.abductionPhase = "Abducted";
      state.hasReachedAbducted = true;
    } else if (avgAbd < 30) {
      state.abductionPhase = "Lowered";
      state.hasReachedAbducted = false;
      state.currentRepIssues.clear();
    }
  } else if (state.abductionPhase === "Abducted") {
    state.maxAbductionAngleInRep = Math.max(state.maxAbductionAngleInRep, avgAbd);
    if (avgAbd < 35 && state.hasReachedAbducted) {
      state.reps += 1;
      state.abductionPhase = "Lowered";
      state.hasReachedAbducted = false;
      onRepCompleted();
    }
  }

  if (elements.hudPhasePill) {
    elements.hudPhasePill.textContent = state.abductionPhase;
    elements.hudPhasePill.className = `hud-phase-pill ${state.abductionPhase.toLowerCase()}`;
  }
  if (elements.stepStanding) elements.stepStanding.textContent = "1. Down (<35°)";
  if (elements.stepDown) elements.stepDown.textContent = "2. Raising (35°-85°)";
  if (elements.stepUp) elements.stepUp.textContent = "3. Abducted (>85°)";

  if (state.abductionPhase === "Lowered") {
    if (elements.stepStanding) elements.stepStanding.className = "phase-step active";
    if (elements.stepDown) elements.stepDown.className = "phase-step";
    if (elements.stepUp) elements.stepUp.className = "phase-step";
  } else if (state.abductionPhase === "Raising") {
    if (elements.stepStanding) elements.stepStanding.className = "phase-step";
    if (elements.stepDown) elements.stepDown.className = "phase-step active";
    if (elements.stepUp) elements.stepUp.className = "phase-step";
  } else if (state.abductionPhase === "Abducted") {
    if (elements.stepStanding) elements.stepStanding.className = "phase-step";
    if (elements.stepDown) elements.stepDown.className = "phase-step";
    if (elements.stepUp) elements.stepUp.className = "phase-step active-emerald";
  }
}

function updateShoulderWarningBanner(avgAbd) {
  const issues = state.activeIssues;

  if (issues.length > 0) {
    state.bufferedBanner = {
      className: "coach-hud-banner form-banner-error",
      icon: "⚠️",
      title: "Form Issue Detected",
      tag: issues[0],
      message: issues[0] ? `⚠️ ${issues[0]}` : "Form issue detected."
    };
  } else {
    state.bufferedBanner = {
      className: "coach-hud-banner form-banner-ok",
      icon: "✓",
      title: "Form Status: Symmetrical",
      tag: null,
      message: `Bilateral Abduction: ${avgAbd}°. Arms moving synchronously with level shoulders.`
    };
  }
}

// ============================================================================
// Protocol 3: Spine & Posture Alignment (Ear, Shoulder, Hip)
// Rep counting OFF, shows live posture score
// ============================================================================
function analyzeSpine(raw2D, smooth2D, isTorsoVisible, idxLEar, idxREar, idxLShoulder, idxRShoulder, idxLHip, idxRHip, width, height) {
  const shoulderTilt = state.metrics.shoulderTilt;
  const hipTilt = state.metrics.hipTilt;
  const tiltScore = Math.max(0, 100 - (shoulderTilt * 4 + hipTilt * 4));
  state.metrics.symmetryScore = Math.round(tiltScore);

  if (!isTorsoVisible) {
    state.isVisibilityGated = true;
    showGatedWarning("Move fully into frame: Torso, shoulders, and hips needed for posture alignment.");
    renderProtocolMetricsLive([
      { label: "Ear-Shoulder-Hip Align", val: "Move fully into frame", range: "Plumb line: 90°", pct: 0 },
      { label: "Forward Head Angle", val: "Move fully into frame", range: "Optimal: < 15°", pct: 0 },
      { label: "Shoulder Tilt", val: `${shoulderTilt}°`, range: "Level: < 3°", pct: 0 },
      { label: "Hip-Line Tilt", val: `${hipTilt}°`, range: "Level: < 3°", pct: 0 },
      { label: "Live Posture Score", val: "--", range: "Target: > 85%", pct: 0 }
    ]);
    return;
  }

  // Ear-Shoulder forward head calculation
  const earY = (raw2D[idxLEar].y + raw2D[idxREar].y) / 2;
  const earX = (raw2D[idxLEar].x + raw2D[idxREar].x) / 2;
  const shoulderY = (raw2D[idxLShoulder].y + raw2D[idxRShoulder].y) / 2;
  const shoulderX = (raw2D[idxLShoulder].x + raw2D[idxRShoulder].x) / 2;

  const dxHead = (earX - shoulderX) * width;
  const dyHead = (shoulderY - earY) * height;
  const forwardHeadAngle = Math.round((Math.atan2(Math.abs(dxHead), Math.abs(dyHead)) * 180) / Math.PI);

  const trunkAlignment = Math.abs(90 - state.metrics.trunkAngle);
  const postureScore = Math.max(0, Math.min(100, Math.round(100 - (shoulderTilt * 3 + hipTilt * 3 + trunkAlignment * 2 + forwardHeadAngle * 1.5))));
  state.postureScore = postureScore;

  if (elements.stepStanding) setTextIfChanged(elements.stepStanding, "1. Plumb Line");
  if (elements.stepDown) setTextIfChanged(elements.stepDown, "2. Shoulder Level");
  if (elements.stepUp) setTextIfChanged(elements.stepUp, "3. Hip Alignment");

  const issues = [];
  if (shoulderTilt > 4) issues.push(`Shoulders uneven (${shoulderTilt}° tilt)`);
  if (hipTilt > 4) issues.push(`Pelvic tilt detected (${hipTilt}°)`);
  if (forwardHeadAngle > 18) issues.push(`Forward head posture (${forwardHeadAngle}°)`);

  state.activeIssues = issues;
  if (issues.length > 0) {
    state.bufferedBanner = {
      className: "coach-hud-banner form-banner-caution",
      icon: "ℹ️",
      title: "Alignment Advisory",
      tag: issues[0],
      message: issues[0] ? `ℹ️ ${issues[0]}` : "Alignment issue detected."
    };
  } else {
    state.bufferedBanner = {
      className: "coach-hud-banner form-banner-ok",
      icon: "✓",
      title: "Posture Alignment: Excellent",
      tag: null,
      message: "Spine, shoulders, and hips are well-aligned along the vertical gravity line."
    };
  }

  renderProtocolMetricsLive([
    { label: "Ear-Shoulder-Hip Align", val: `${state.metrics.trunkAngle}°`, range: "Plumb line: 90°", pct: Math.min(100, (state.metrics.trunkAngle / 90) * 100) },
    { label: "Forward Head Angle", val: `${forwardHeadAngle}°`, range: "Optimal: < 15°", pct: Math.min(100, (forwardHeadAngle / 45) * 100) },
    { label: "Shoulder Tilt", val: `${shoulderTilt}°`, range: "Level: < 3°", pct: Math.min(100, (shoulderTilt / 15) * 100) },
    { label: "Hip-Line Tilt", val: `${hipTilt}°`, range: "Level: < 3°", pct: Math.min(100, (hipTilt / 15) * 100) },
    { label: "Live Posture Score", val: `${postureScore}%`, range: "Target: > 85%", pct: postureScore }
  ]);
}

// ============================================================================
// Protocol 4: Full-Body Biomechanics (All Joints)
// Rep counting OFF, shows every joint angle and left/right symmetry
// ============================================================================
function analyzeFullBody(isLeftLegVisible, isRightLegVisible, isLeftArmVisible, isRightArmVisible) {
  const kneeSym = calculateSymmetry(state.metrics.leftKneeAngle, state.metrics.rightKneeAngle);
  const hipSym = calculateSymmetry(state.metrics.leftHipAngle, state.metrics.rightHipAngle);
  const elbowSym = calculateSymmetry(state.metrics.leftElbowAngle, state.metrics.rightElbowAngle);
  const shoulderSym = calculateSymmetry(state.metrics.leftShoulderAngle, state.metrics.rightShoulderAngle);
  const globalSym = Math.round((kneeSym + hipSym + elbowSym + shoulderSym) / 4);
  state.metrics.symmetryScore = globalSym;

  if (elements.stepStanding) setTextIfChanged(elements.stepStanding, "1. Upper Body");
  if (elements.stepDown) setTextIfChanged(elements.stepDown, "2. Core & Spine");
  if (elements.stepUp) setTextIfChanged(elements.stepUp, "3. Lower Body");

  state.bufferedBanner = {
    className: "coach-hud-banner form-banner-ok",
    icon: "✓",
    title: "Full-Body Kinematics Active",
    tag: null,
    message: `Tracking all 33 joints with 3D metric coordinates. Global bilateral symmetry is ${globalSym}%.`
  };

  renderProtocolMetricsLive([
    { label: "Knees (L / R)", val: `${state.metrics.leftKneeAngle}° / ${state.metrics.rightKneeAngle}°`, range: "0°-180°", pct: 0 },
    { label: "Hips (L / R)", val: `${state.metrics.leftHipAngle}° / ${state.metrics.rightHipAngle}°`, range: "0°-180°", pct: 0 },
    { label: "Elbows (L / R)", val: `${state.metrics.leftElbowAngle}° / ${state.metrics.rightElbowAngle}°`, range: "0°-180°", pct: 0 },
    { label: "Shoulders (L / R)", val: `${state.metrics.leftShoulderAngle}° / ${state.metrics.rightShoulderAngle}°`, range: "0°-180°", pct: 0 },
    { label: "Global Symmetry", val: `${globalSym}%`, range: "> 90%", pct: globalSym }
  ]);
}

// ============================================================================
// Dynamic Stats Panel Rebuilder (Requirement 2)
// Rebuilds stats panel so it shows ONLY metrics of selected protocol
// ============================================================================
function rebuildStatsPanel(protocolId) {
  const protocol = PROTOCOLS[protocolId] || PROTOCOLS.squat;
  if (!elements.metricsGrid) return;

  let html = "";
  for (const m of protocol.metrics) {
    const isDual = !!m.dual;
    const initialVal = isDual ? "--° / --°" : "--°";
    html += `
      <div class="metric-item ${isDual ? 'is-dual' : ''}" data-metric-id="${m.id}">
        <div class="metric-info">
          <span class="metric-name" title="${m.label}">${m.label}</span>
          <span class="metric-range">${m.range}</span>
        </div>
        <div class="metric-value-wrap">
          <span class="metric-value ${isDual ? 'metric-dual' : ''}" id="val-${m.id}">${initialVal}</span>
          <div class="meter-bar" style="${isDual ? 'display: none !important;' : ''}"><div class="meter-fill" id="meter-${m.id}" style="width: 0%"></div></div>
        </div>
      </div>
    `;
  }
  elements.metricsGrid.innerHTML = html;
}

function renderProtocolMetricsLive(metricsList) {
  state.currentMetricsData = metricsList;
}

function showGatedWarning(message) {
  state.bufferedBanner = {
    className: "coach-hud-banner form-banner-caution",
    icon: "⚠️",
    title: "Visibility Gated",
    tag: "Move into frame",
    message: message
  };
}

// ============================================================================
// High-Visibility Physiotherapy Skeleton Renderer (Requirement 5)
// Highlights ONLY joints used by the active protocol, dims all others
// ============================================================================
function drawCustomSkeleton(ctx, landmarks, width, height) {
  ctx.save();

  const connections = PoseLandmarker.POSE_CONNECTIONS;
  const faultedJoints = state.faultedJointIndices;
  const protocol = PROTOCOLS[state.activeProtocol] || PROTOCOLS.squat;
  const activeJoints = protocol.targetJointIndices;

  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // 1. Draw Connectors / Bones
  for (const conn of connections) {
    const p1 = landmarks[conn.start];
    const p2 = landmarks[conn.end];

    if ((p1.visibility && p1.visibility < 0.35) || (p2.visibility && p2.visibility < 0.35)) {
      continue;
    }

    const x1 = p1.x * width;
    const y1 = p1.y * height;
    const x2 = p2.x * width;
    const y2 = p2.y * height;

    const isConnActive = activeJoints.has(conn.start) && activeJoints.has(conn.end);
    const isConnFaulted = isConnActive && faultedJoints.has(conn.start) && faultedJoints.has(conn.end);

    if (isConnActive) {
      if (isConnFaulted) {
        ctx.lineWidth = 6;
        ctx.strokeStyle = "#DC2626";
        ctx.globalAlpha = 0.95;
      } else {
        ctx.lineWidth = 4.5;
        ctx.strokeStyle = "#16A34A";
        ctx.globalAlpha = 0.95;
      }
    } else {
      // Dimmed bone for non-active protocol limb
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = "rgba(156, 163, 175, 0.4)";
      ctx.globalAlpha = 0.35;
    }

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  // 2. Draw Joint Markers (Active = bold highlighted; Inactive = dimmed)
  for (let i = 0; i < landmarks.length; i++) {
    const lm = landmarks[i];
    if (lm.visibility && lm.visibility < 0.35) continue;
    if (i > 0 && i < 11 && !activeJoints.has(i)) continue;

    const x = lm.x * width;
    const y = lm.y * height;
    const isActiveJoint = activeJoints.has(i);
    const isFaulted = isActiveJoint && faultedJoints.has(i);

    if (isActiveJoint) {
      if (isFaulted) {
        ctx.globalAlpha = 0.95;
        ctx.fillStyle = "#DC2626";
        ctx.beginPath();
        ctx.arc(x, y, 9, 0, Math.PI * 2);
        ctx.fill();

        ctx.globalAlpha = 1.0;
        ctx.fillStyle = "#FFFFFF";
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.globalAlpha = 0.9;
        ctx.fillStyle = "#16A34A";
        ctx.beginPath();
        ctx.arc(x, y, 7.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.globalAlpha = 1.0;
        ctx.fillStyle = "#FFFFFF";
        ctx.beginPath();
        ctx.arc(x, y, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      // Dimmed joint marker
      ctx.globalAlpha = 0.3;
      ctx.fillStyle = "rgba(156, 163, 175, 0.6)";
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  ctx.restore();
}

function drawAngleBadge(ctx, angle, x, y) {
  ctx.save();
  ctx.font = "bold 13px 'JetBrains Mono', monospace";
  const text = `${angle}°`;
  const padding = 5;
  const metrics = ctx.measureText(text);
  const bgW = metrics.width + padding * 2;
  const bgH = 18;

  const badgeX = x + 12;
  const badgeY = y - 10;

  ctx.fillStyle = "rgba(255, 255, 255, 0.95)";
  ctx.strokeStyle = "#16A34A";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(badgeX, badgeY, bgW, bgH, 4);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#14532D";
  ctx.fillText(text, badgeX + padding, badgeY + 13);
  ctx.restore();
}

function faultedJointIndicesAdd(set, indices) {
  for (const idx of indices) set.add(idx);
}

// ============================================================================
// Squat State Machine
// ============================================================================
function updateSquatStateMachine(kneeAngle) {
  state.dominantKneeAngle = kneeAngle;
  if (elements.hudKneeAngle) {
    elements.hudKneeAngle.textContent = `${kneeAngle}°`;
  }

  if (state.squatPhase === "Standing") {
    if (kneeAngle <= 160 && kneeAngle > 100) {
      state.squatPhase = "Going down";
      state.hasReachedDown = false;
      state.minKneeAngleInRep = kneeAngle;
      state.currentRepIssues.clear();
    } else if (kneeAngle <= 100) {
      state.squatPhase = "Up";
      state.hasReachedDown = true;
      state.minKneeAngleInRep = kneeAngle;
    }
  } else if (state.squatPhase === "Going down") {
    if (kneeAngle <= 100) {
      state.squatPhase = "Up";
      state.hasReachedDown = true;
    } else if (kneeAngle > 160) {
      state.squatPhase = "Standing";
      state.hasReachedDown = false;
      state.currentRepIssues.clear();
    }
  } else if (state.squatPhase === "Up") {
    if (kneeAngle > 160 && state.hasReachedDown) {
      state.reps += 1;
      state.squatPhase = "Standing";
      state.hasReachedDown = false;
      onRepCompleted();
    } else if (kneeAngle <= 100) {
      state.hasReachedDown = true;
    }
  }

  updateSquatHud(kneeAngle);
}

function updateSquatHud(kneeAngle) {
  if (!elements.hudPhasePill) return;

  const phase = state.squatPhase;
  setTextIfChanged(elements.hudPhasePill, phase);

  let pillClass = "hud-phase-pill";
  let step1Class = "phase-step";
  let step2Class = "phase-step";
  let step3Class = "phase-step";

  if (phase === "Standing") {
    pillClass += " standing";
    step1Class += " active";
  } else if (phase === "Going down") {
    pillClass += " going-down";
    step2Class += " active";
  } else if (phase === "Up") {
    pillClass += " up";
    step3Class += " active-emerald";
  }

  setClassIfChanged(elements.hudPhasePill, pillClass);
  if (elements.stepStanding) setClassIfChanged(elements.stepStanding, step1Class);
  if (elements.stepDown) setClassIfChanged(elements.stepDown, step2Class);
  if (elements.stepUp) setClassIfChanged(elements.stepUp, step3Class);
}

function updateFormWarningBanner() {
  const issues = state.activeIssues;
  const kneeAngle = state.dominantKneeAngle;

  if (issues.length > 0) {
    let msg = "";
    if (issues.includes("Knees caving inward")) {
      msg = "⚠️ Knees caving inward! Push your knees outward over your toes.";
    } else if (issues.includes("Torso leaning too far forward")) {
      msg = "⚠️ Torso leaning too far forward! Keep your chest upright and proud.";
    } else if (issues.includes("Not reaching enough depth")) {
      msg = "⚠️ Not reaching enough depth! Squat lower until thighs are parallel (<100°).";
    } else {
      msg = issues[0] ? `⚠️ ${issues[0]}` : "Form issue detected.";
    }
    state.bufferedBanner = {
      className: "coach-hud-banner form-banner-error",
      icon: "⚠️",
      title: "Form Issue Detected",
      tag: issues[0],
      message: msg
    };
  } else {
    let msg = "";
    if (state.squatPhase === "Standing") {
      msg = `Standing tall (${kneeAngle}°). Bend hips and knees to initiate squat.`;
    } else if (state.squatPhase === "Going down") {
      msg = `Going down (${kneeAngle}°)... Clean form, lowering steadily.`;
    } else if (state.squatPhase === "Up") {
      msg = `Depth reached (${kneeAngle}°)! Push up through heels to complete rep.`;
    }
    state.bufferedBanner = {
      className: "coach-hud-banner form-banner-ok",
      icon: "✓",
      title: "Form Status: Optimal",
      tag: null,
      message: msg
    };
  }
}

// ============================================================================
// Repetition Completion & Form Scoring (0 to 100)
// ============================================================================
function onRepCompleted() {
  const issuesArr = Array.from(state.currentRepIssues);

  let repScore = 100;
  if (issuesArr.includes("Knees caving inward")) repScore -= 25;
  if (issuesArr.includes("Torso leaning too far forward")) repScore -= 20;
  if (issuesArr.includes("Not reaching enough depth")) repScore -= 25;
  if (issuesArr.includes("Asymmetrical arm height")) repScore -= 20;
  if (issuesArr.includes("Bent elbows during raise")) repScore -= 15;
  if (issuesArr.includes("Shoulder hiking")) repScore -= 15;

  const kneeDiff = Math.abs(state.metrics.leftKneeAngle - state.metrics.rightKneeAngle);
  if (kneeDiff > 14) repScore -= Math.min(15, Math.round(kneeDiff * 0.5));

  repScore = Math.max(0, Math.min(100, Math.round(repScore)));
  state.formScore = repScore;

  const repEntry = {
    repNumber: state.reps,
    score: repScore,
    minKneeAngle: Math.round(state.minKneeAngleInRep),
    issues: issuesArr.length > 0 ? issuesArr : ["Clean Form"],
    time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
    protocol: PROTOCOLS[state.activeProtocol].name
  };
  state.repHistory.unshift(repEntry);

  if (elements.hudLargeRepCount) {
    elements.hudLargeRepCount.textContent = state.reps;
    elements.hudLargeRepCount.classList.add("pulse");
    setTimeout(() => elements.hudLargeRepCount.classList.remove("pulse"), 350);
  }
  if (elements.repCount) elements.repCount.textContent = state.reps;
  if (elements.formScoreVal) {
    elements.formScoreVal.textContent = `${repScore}%`;
    elements.formScoreVal.style.color = repScore >= 85 ? "var(--accent-emerald)" : (repScore >= 70 ? "var(--accent-amber)" : "var(--accent-rose)");
  }

  const progressPct = Math.min(100, (state.reps / state.repTarget) * 100);
  if (elements.repProgressFill) elements.repProgressFill.style.width = `${progressPct}%`;
  if (elements.repStreakLabel) elements.repStreakLabel.textContent = `Streak: ${state.reps}`;

  renderRepHistory();

  state.currentRepIssues.clear();
  state.minKneeAngleInRep = 180;

  const issueSummary = issuesArr.length > 0 ? issuesArr.join(", ") : "Clean form!";
  showToast(`Rep #${state.reps} completed! Score: ${repScore}% (${issueSummary})`, issuesArr.length > 0 ? "warn" : "info");
}

function renderRepHistory() {
  const container = elements.repHistoryList;
  if (!container) return;

  if (state.repHistory.length === 0) {
    container.innerHTML = `<div class="rep-history-empty" id="rep-history-empty">No completed reps yet. Complete a movement to analyze form issues.</div>`;
    if (elements.avgScoreBadge) elements.avgScoreBadge.textContent = "Avg: --";
    return;
  }

  const totalScore = state.repHistory.reduce((acc, r) => acc + r.score, 0);
  const avg = Math.round(totalScore / state.repHistory.length);
  if (elements.avgScoreBadge) {
    elements.avgScoreBadge.textContent = `Avg: ${avg}%`;
  }

  let html = "";
  for (const rep of state.repHistory) {
    let scoreClass = "score-good";
    if (rep.score < 70) scoreClass = "score-poor";
    else if (rep.score < 85) scoreClass = "score-fair";

    const issuesHtml = rep.issues.map(iss => {
      const isClean = iss === "Clean Form";
      return `<span class="issue-tag ${isClean ? 'clean' : 'fault'}">${isClean ? '✓ Clean Execution' : '⚠️ ' + iss}</span>`;
    }).join("");

    html += `
      <div class="rep-log-item">
        <div class="rep-log-top">
          <span class="rep-log-num">Rep #${rep.repNumber} <span class="rep-log-time">(${rep.minKneeAngle}°)</span></span>
          <span class="rep-score-pill ${scoreClass}">${rep.score}%</span>
        </div>
        <div class="rep-issues-wrap">
          ${issuesHtml}
        </div>
      </div>
    `;
  }

  container.innerHTML = html;
}

function resetSessionCounters() {
  state.reps = 0;
  state.consecutiveGoodReps = 0;
  state.squatPhase = "Standing";
  state.abductionPhase = "Lowered";
  state.hasReachedDown = false;
  state.hasReachedAbducted = false;
  state.faultedJointIndices.clear();
  state.currentRepIssues.clear();
  state.minKneeAngleInRep = 180;
  state.repHistory = [];

  if (elements.hudLargeRepCount) elements.hudLargeRepCount.textContent = "0";
  if (elements.repCount) elements.repCount.textContent = "0";
  if (elements.formScoreVal) elements.formScoreVal.textContent = "100%";
  if (elements.repProgressFill) elements.repProgressFill.style.width = "0%";
  if (elements.repStreakLabel) elements.repStreakLabel.textContent = "Streak: 0";
  renderRepHistory();
  updateSquatHud(180);
}

// ============================================================================
// 3-Second Neutral Standing Calibration
// ============================================================================
function startCalibration() {
  if (!state.isModelReady) {
    showToast("Please wait for the AI model to finish loading.", "warn");
    return;
  }
  if (!state.isCameraRunning) {
    showToast("Please start the webcam or sample video first to calibrate.", "warn");
    return;
  }

  state.calibrationActive = true;
  state.calibrationStartTime = performance.now();
  state.calibrationSamples = [];

  if (elements.calibrationOverlay) {
    elements.calibrationOverlay.style.display = "flex";
  }
  if (elements.calibCountdown) elements.calibCountdown.textContent = "3";
  if (elements.calibProgressBar) elements.calibProgressBar.style.width = "0%";

  showToast("Calibration started: Stand still, facing the camera for 3 seconds.");
}

function updateCalibrationProgress(now) {
  const elapsed = now - state.calibrationStartTime;
  const progress = Math.min(1.0, elapsed / state.calibrationDuration);

  state.calibrationSamples.push({ ...state.rawAngles });

  const remainingSeconds = Math.max(1, Math.ceil((state.calibrationDuration - elapsed) / 1000));
  if (elements.calibCountdown) elements.calibCountdown.textContent = remainingSeconds;
  if (elements.calibProgressBar) elements.calibProgressBar.style.width = `${Math.round(progress * 100)}%`;

  if (elapsed >= state.calibrationDuration) {
    finishCalibration();
  }
}

function finishCalibration() {
  state.calibrationActive = false;
  if (elements.calibrationOverlay) elements.calibrationOverlay.style.display = "none";

  const samples = state.calibrationSamples;
  if (samples.length > 0) {
    const keys = Object.keys(samples[0]);
    const baseline = {};
    for (const key of keys) {
      const sum = samples.reduce((acc, s) => acc + (s[key] || 0), 0);
      baseline[key] = Math.round(sum / samples.length);
    }
    state.baselineAngles = baseline;
    state.isCalibrated = true;

    if (elements.baselineStatusVal) {
      elements.baselineStatusVal.textContent = "Calibrated";
      elements.baselineStatusVal.style.color = "var(--primary-green-hover)";
    }
    showToast("Calibration complete! Neutral standing baseline recorded.");
  } else {
    showToast("Calibration failed: No frames detected. Try again.", "warn");
  }
}

// ============================================================================
// Live Raw vs Smoothed Debug Table
// ============================================================================
function toggleDebugPanel() {
  state.showDebug = !state.showDebug;
  if (elements.debugPanel) {
    elements.debugPanel.style.display = state.showDebug ? "block" : "none";
  }
  if (elements.btnToggleDebug) {
    elements.btnToggleDebug.classList.toggle("active", state.showDebug);
  }
  if (state.showDebug) {
    renderDebugTable();
  }
}

function renderDebugTable() {
  if (!elements.debugTableBody) return;

  const raw = state.rawAngles;
  const smooth = state.smoothedAngles;
  const base = state.baselineAngles;

  const rows = [
    { label: "Left Knee", key: "leftKnee" },
    { label: "Right Knee", key: "rightKnee" },
    { label: "Left Hip", key: "leftHip" },
    { label: "Right Hip", key: "rightHip" },
    { label: "Left Elbow", key: "leftElbow" },
    { label: "Right Elbow", key: "rightElbow" },
    { label: "Left Shoulder", key: "leftShoulder" },
    { label: "Right Shoulder", key: "rightShoulder" },
    { label: "Spine / Trunk", key: "trunkAngle" },
    { label: "Shoulder Tilt", key: "shoulderTilt" },
    { label: "Hip Tilt", key: "hipTilt" }
  ];

  let html = "";
  for (const r of rows) {
    const rawVal = raw[r.key] !== undefined ? `${raw[r.key]}°` : "--";
    const smoothVal = smooth[r.key] !== undefined ? `${smooth[r.key]}°` : "--";
    let baseVal = "--";
    if (base && base[r.key] !== undefined) {
      const delta = (smooth[r.key] ?? 0) - base[r.key];
      const sign = delta >= 0 ? "+" : "";
      baseVal = `${base[r.key]}° (${sign}${delta}°)`;
    }

    html += `
      <tr>
        <td class="joint-name">${r.label}</td>
        <td class="raw-val">${rawVal}</td>
        <td class="smooth-val">${smoothVal}</td>
        <td class="baseline-val">${baseVal}</td>
      </tr>
    `;
  }

  elements.debugTableBody.innerHTML = html;
}

// ============================================================================
// Protocol Switching Handler (Requirements 2, 4, 7)
// ============================================================================
function setProtocol(protocolId) {
  // Normalize alias IDs if user passed legacy values
  if (protocolId === "arm-raise") protocolId = "shoulder";
  if (protocolId === "posture") protocolId = "spine";
  if (protocolId === "free") protocolId = "fullbody";

  const protocol = PROTOCOLS[protocolId] || PROTOCOLS.squat;
  state.activeProtocol = protocolId;

  // Requirement 7: Add console.log("Active protocol:", name) when it changes
  console.log("Active protocol:", protocol.name);

  // Sync select element if needed
  if (elements.exerciseSelect && elements.exerciseSelect.value !== protocolId) {
    elements.exerciseSelect.value = protocolId;
  }
  if (elements.activeExerciseBadge) {
    elements.activeExerciseBadge.textContent = protocol.name.split(" ")[0];
  }

  // Requirement 2: Reset rep count and current phase
  resetSessionCounters();

  // Requirement 2: Clear warning banner
  state.bufferedBanner = {
    className: "coach-hud-banner form-banner-ok",
    icon: "✓",
    title: "Form Status: Optimal",
    tag: null,
    message: `Ready. ${protocol.instruction}`
  };

  // Requirement 2: Rebuild stats panel to show ONLY metrics of selected protocol
  rebuildStatsPanel(protocolId);
  updateStatsPanelDom();

  // Requirement 4: Show active protocol's name and one-line instruction under camera
  if (elements.protocolInstructionName) {
    elements.protocolInstructionName.textContent = `${protocol.name}:`;
  }
  if (elements.protocolInstructionText) {
    elements.protocolInstructionText.textContent = protocol.instruction;
  }
  if (elements.stageOnboardingChipText) {
    elements.stageOnboardingChipText.textContent = protocol.instruction;
  }

  // Update Protocol Card Title
  if (elements.protocolCardTitle) {
    elements.protocolCardTitle.textContent = protocol.name;
  }
  if (elements.protocolCardDesc) {
    if (protocolId === "squat") elements.protocolCardDesc.textContent = "Knee & Hip Kinematics, Depth, and Valgus";
    else if (protocolId === "shoulder") elements.protocolCardDesc.textContent = "Arm-to-Torso Abduction & Shoulder Tilt";
    else if (protocolId === "spine") elements.protocolCardDesc.textContent = "Plumb Line & Posture Alignment";
    else elements.protocolCardDesc.textContent = "3D Kinematics and Global Symmetry";
  }

  // Adapt Rep Card according to repCounting flag
  if (elements.repCardTitle) {
    if (protocol.repCounting) {
      elements.repCardTitle.textContent = protocolId === "squat" ? "Squat Rep Counter" : "Shoulder Abduction Counter";
      if (elements.repCardSubtitle) elements.repCardSubtitle.textContent = "Real-Time Biomechanical Tracking";
      if (elements.repUnit) elements.repUnit.textContent = "Completed Reps";
      if (elements.hudPhasePill) elements.hudPhasePill.textContent = protocolId === "squat" ? "Standing" : "Lowered";
      if (protocolId === "squat") {
        if (elements.stepStanding) elements.stepStanding.textContent = "1. Standing (>160°)";
        if (elements.stepDown) elements.stepDown.textContent = "2. Going down (<100°)";
        if (elements.stepUp) elements.stepUp.textContent = "3. Up (>160°)";
      } else if (protocolId === "shoulder") {
        if (elements.stepStanding) elements.stepStanding.textContent = "1. Down (<35°)";
        if (elements.stepDown) elements.stepDown.textContent = "2. Raising (35°-85°)";
        if (elements.stepUp) elements.stepUp.textContent = "3. Abducted (>85°)";
      }
    } else {
      elements.repCardTitle.textContent = protocolId === "spine" ? "Spine & Posture Assessment" : "Full-Body Telemetry";
      if (elements.repCardSubtitle) elements.repCardSubtitle.textContent = "Continuous Posture & Alignment Monitoring";
      if (elements.repUnit) elements.repUnit.textContent = protocolId === "spine" ? "Live Posture Score" : "Global Symmetry";
      if (elements.hudPhasePill) elements.hudPhasePill.textContent = protocolId === "spine" ? "Live Posture" : "Free Assessment";
      if (elements.repCount) elements.repCount.textContent = "100%";
      if (protocolId === "spine") {
        if (elements.stepStanding) elements.stepStanding.textContent = "1. Plumb Line";
        if (elements.stepDown) elements.stepDown.textContent = "2. Shoulder Level";
        if (elements.stepUp) elements.stepUp.textContent = "3. Hip Alignment";
      } else {
        if (elements.stepStanding) elements.stepStanding.textContent = "1. Upper Body";
        if (elements.stepDown) elements.stepDown.textContent = "2. Core & Spine";
        if (elements.stepUp) elements.stepUp.textContent = "3. Lower Body";
      }
    }
  }

  showToast(`Switched to protocol: ${protocol.name}`);
}

// ============================================================================
// Session Persistence & LocalStorage Management (Requirement 6)
// ============================================================================
function getStoredSessions() {
  try {
    const raw = localStorage.getItem(SESSIONS_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch (e) {
    console.warn("Error reading sessions from localStorage:", e);
    return [];
  }
}

function saveSessionToStorage(session) {
  try {
    const sessions = getStoredSessions();
    sessions.unshift(session);
    localStorage.setItem(SESSIONS_STORAGE_KEY, JSON.stringify(sessions));
    return sessions;
  } catch (e) {
    console.error("Error saving session to localStorage:", e);
    return [];
  }
}

function saveCurrentSession() {
  if (state.reps === 0 && state.repHistory.length === 0 && PROTOCOLS[state.activeProtocol].repCounting) {
    showToast("No reps completed in this session to save.", "warn");
    return;
  }

  const now = new Date();
  const dateStr = now.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric"
  }) + " " + now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  const totalScore = state.repHistory.reduce((acc, r) => acc + r.score, 0);
  const avgFormScore = state.repHistory.length > 0 
    ? Math.round(totalScore / state.repHistory.length) 
    : (PROTOCOLS[state.activeProtocol].repCounting ? state.formScore : state.postureScore);

  const issueFreq = {};
  for (const rep of state.repHistory) {
    for (const iss of rep.issues) {
      if (iss !== "Clean Form") {
        issueFreq[iss] = (issueFreq[iss] || 0) + 1;
      }
    }
  }

  let mostCommonIssue = "None (Clean Form)";
  let maxCount = 0;
  for (const [iss, count] of Object.entries(issueFreq)) {
    if (count > maxCount) {
      maxCount = count;
      mostCommonIssue = iss;
    }
  }

  // Requirement 6: Save the protocol name with each session in localStorage
  const sessionObj = {
    id: "sess_" + Date.now(),
    date: dateStr,
    timestamp: now.getTime(),
    protocol: PROTOCOLS[state.activeProtocol].name,
    totalReps: state.reps,
    avgFormScore: avgFormScore,
    mostCommonIssue: mostCommonIssue,
    repTarget: state.repTarget,
    repsData: [...state.repHistory]
  };

  saveSessionToStorage(sessionObj);
  showToast(`Saved session (${sessionObj.protocol}) with ${state.reps} reps! Form Score: ${avgFormScore}%`);

  if (state.activeTab === "therapist") {
    renderTherapistSummary();
  }
}

function clearAllSessions() {
  if (confirm("Are you sure you want to clear all stored therapy sessions? This cannot be undone.")) {
    localStorage.removeItem(SESSIONS_STORAGE_KEY);
    renderTherapistSummary();
    showToast("All historical sessions cleared.", "info");
  }
}

function seedSampleSessions() {
  const dummySessions = [
    {
      id: "sess_demo_1",
      date: "Nov 24, 2026 10:15 AM",
      timestamp: Date.now() - 6 * 86400000,
      protocol: "Squat Form & Flexion",
      totalReps: 8,
      avgFormScore: 68,
      mostCommonIssue: "Not reaching enough depth",
      repTarget: 10
    },
    {
      id: "sess_demo_2",
      date: "Nov 26, 2026 04:30 PM",
      timestamp: Date.now() - 4 * 86400000,
      protocol: "Bilateral Shoulder Abduction",
      totalReps: 10,
      avgFormScore: 78,
      mostCommonIssue: "Bent elbows during raise",
      repTarget: 10
    },
    {
      id: "sess_demo_3",
      date: "Nov 28, 2026 11:00 AM",
      timestamp: Date.now() - 2 * 86400000,
      protocol: "Spine & Posture Alignment",
      totalReps: 0,
      avgFormScore: 88,
      mostCommonIssue: "Forward head posture",
      repTarget: 0
    },
    {
      id: "sess_demo_4",
      date: "Nov 30, 2026 09:20 AM",
      timestamp: Date.now() - 1 * 86400000,
      protocol: "Squat Form & Flexion",
      totalReps: 15,
      avgFormScore: 94,
      mostCommonIssue: "None (Clean Form)",
      repTarget: 15
    }
  ];

  localStorage.setItem(SESSIONS_STORAGE_KEY, JSON.stringify(dummySessions));
  renderTherapistSummary();
  showToast("Loaded sample clinical progression data with protocol records!");
}

// ============================================================================
// Therapist Summary View & Form Trajectory Chart (Requirement 6)
// ============================================================================
function renderTherapistSummary() {
  const sessions = getStoredSessions();
  const totalCount = sessions.length;

  if (elements.sessionCountBadge) {
    elements.sessionCountBadge.textContent = `${totalCount} ${totalCount === 1 ? 'Session' : 'Sessions'}`;
  }

  if (totalCount === 0) {
    if (elements.kpiTotalSessions) elements.kpiTotalSessions.textContent = "0";
    if (elements.kpiTotalReps) elements.kpiTotalReps.textContent = "0";
    if (elements.kpiAvgScore) elements.kpiAvgScore.textContent = "--%";
    if (elements.kpiTopFault) elements.kpiTopFault.textContent = "None logged";
    if (elements.therapistSessionsTbody) elements.therapistSessionsTbody.innerHTML = "";
    if (elements.tableEmptyMsg) elements.tableEmptyMsg.style.display = "block";
    if (elements.chartEmptyMsg) elements.chartEmptyMsg.style.display = "flex";
    drawEmptyProgressChart();
    return;
  }

  if (elements.tableEmptyMsg) elements.tableEmptyMsg.style.display = "none";
  if (elements.chartEmptyMsg) elements.chartEmptyMsg.style.display = "none";

  const totalReps = sessions.reduce((acc, s) => acc + (s.totalReps || 0), 0);
  const avgScore = Math.round(sessions.reduce((acc, s) => acc + (s.avgFormScore || 0), 0) / totalCount);

  const faultCounts = {};
  for (const s of sessions) {
    const f = s.mostCommonIssue;
    if (f && f !== "None (Clean Form)") {
      faultCounts[f] = (faultCounts[f] || 0) + 1;
    }
  }
  let topFault = "None (Good Form)";
  let topFaultCount = 0;
  for (const [fault, count] of Object.entries(faultCounts)) {
    if (count > topFaultCount) {
      topFaultCount = count;
      topFault = fault;
    }
  }

  if (elements.kpiTotalSessions) elements.kpiTotalSessions.textContent = totalCount;
  if (elements.kpiTotalReps) elements.kpiTotalReps.textContent = totalReps;
  if (elements.kpiAvgScore) elements.kpiAvgScore.textContent = `${avgScore}%`;
  if (elements.kpiTopFault) elements.kpiTopFault.textContent = topFault;

  // Requirement 6: Show protocol name as a column in the Therapist Summary table
  if (elements.therapistSessionsTbody) {
    let tbodyHtml = "";
    for (let i = 0; i < sessions.length; i++) {
      const s = sessions[i];
      let scoreBadgeClass = "badge-emerald";
      if (s.avgFormScore < 70) scoreBadgeClass = "badge-rose";
      else if (s.avgFormScore < 85) scoreBadgeClass = "badge-amber";

      const isClean = !s.mostCommonIssue || s.mostCommonIssue.includes("None");
      const issueBadgeClass = isClean ? "badge-emerald" : "badge-amber";

      tbodyHtml += `
        <tr>
          <td class="date-cell">
            <span class="cell-main-text">${s.date}</span>
            <span class="cell-sub-text">Session #${totalCount - i}</span>
          </td>
          <td>
            <span class="protocol-cell-pill">${s.protocol || 'Squat Form & Flexion'}</span>
          </td>
          <td>
            <span class="cell-bold">${s.totalReps}</span>
            <span class="cell-sub-text">reps</span>
          </td>
          <td>
            <span class="score-badge ${scoreBadgeClass}">${s.avgFormScore}%</span>
          </td>
          <td>
            <span class="issue-pill ${issueBadgeClass}">${s.mostCommonIssue || "Clean Form"}</span>
          </td>
        </tr>
      `;
    }
    elements.therapistSessionsTbody.innerHTML = tbodyHtml;
  }

  drawProgressChart(sessions);
}

function drawEmptyProgressChart() {
  const canvas = elements.progressChartCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function drawProgressChart(sessions) {
  const canvas = elements.progressChartCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = rect.width > 0 ? rect.width : 700;
  const height = 260;

  canvas.width = width * dpr;
  canvas.height = height * dpr;
  ctx.scale(dpr, dpr);

  ctx.clearRect(0, 0, width, height);

  const chartData = [...sessions].reverse();
  const paddingLeft = 50;
  const paddingRight = 30;
  const paddingTop = 25;
  const paddingBottom = 40;
  const plotW = width - paddingLeft - paddingRight;
  const plotH = height - paddingTop - paddingBottom;

  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(225, 237, 228, 0.8)";
  ctx.fillStyle = "#6B7280";
  ctx.font = "11px 'Inter', sans-serif";
  ctx.textAlign = "right";

  const yTicks = [0, 25, 50, 75, 100];
  for (const tick of yTicks) {
    const y = paddingTop + plotH - (tick / 100) * plotH;
    ctx.beginPath();
    ctx.moveTo(paddingLeft, y);
    ctx.lineTo(width - paddingRight, y);
    ctx.stroke();
    ctx.fillText(`${tick}%`, paddingLeft - 8, y + 4);
  }

  const targetY = paddingTop + plotH - (85 / 100) * plotH;
  ctx.save();
  ctx.strokeStyle = "rgba(22, 163, 74, 0.4)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(paddingLeft, targetY);
  ctx.lineTo(width - paddingRight, targetY);
  ctx.stroke();
  ctx.fillStyle = "#15803D";
  ctx.textAlign = "right";
  ctx.fillText("Target 85%", width - paddingRight, targetY - 8);
  ctx.restore();

  const points = chartData.map((s, i) => {
    const x = chartData.length === 1 
      ? paddingLeft + plotW / 2 
      : paddingLeft + (i / (chartData.length - 1)) * plotW;
    const score = Math.max(0, Math.min(100, s.avgFormScore || 0));
    const y = paddingTop + plotH - (score / 100) * plotH;
    return { x, y, score, session: s };
  });

  if (points.length > 1) {
    ctx.save();
    const grad = ctx.createLinearGradient(0, paddingTop, 0, paddingTop + plotH);
    grad.addColorStop(0, "rgba(220, 252, 231, 0.85)");
    grad.addColorStop(1, "rgba(220, 252, 231, 0.05)");

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(points[0].x, paddingTop + plotH);
    for (const p of points) {
      ctx.lineTo(p.x, p.y);
    }
    ctx.lineTo(points[points.length - 1].x, paddingTop + plotH);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  ctx.save();
  ctx.strokeStyle = "#16A34A";
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.shadowColor = "rgba(22, 163, 74, 0.25)";
  ctx.shadowBlur = 8;
  ctx.beginPath();
  for (let i = 0; i < points.length; i++) {
    if (i === 0) ctx.moveTo(points[i].x, points[i].y);
    else ctx.lineTo(points[i].x, points[i].y);
  }
  ctx.stroke();
  ctx.restore();

  for (const p of points) {
    ctx.fillStyle = p.score >= 85 ? "#16A34A" : (p.score >= 70 ? "#F59E0B" : "#DC2626");
    ctx.beginPath();
    ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#14532D";
    ctx.font = "bold 11px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText(`${p.score}%`, p.x, p.y - 12);

    ctx.fillStyle = "#6B7280";
    ctx.font = "10px 'Inter', sans-serif";
    const dateLabel = (p.session.date || '').split(" ")[0] || `S#${p.session.totalReps}`;
    ctx.fillText(dateLabel, p.x, paddingTop + plotH + 16);
  }
}

function downloadReportCSV() {
  const sessions = getStoredSessions();
  if (sessions.length === 0) {
    showToast("No historical session data to export.", "warn");
    return;
  }

  let csv = "Session ID,Date,Protocol,Total Reps,Average Form Score (%),Most Common Issue,Rep Target\n";
  for (const s of sessions) {
    const escapedIssue = `"${(s.mostCommonIssue || 'Clean Form').replace(/"/g, '""')}"`;
    const escapedDate = `"${(s.date || '').replace(/"/g, '""')}"`;
    const escapedProto = `"${(s.protocol || 'Squat Form & Flexion').replace(/"/g, '""')}"`;
    csv += `${s.id},${escapedDate},${escapedProto},${s.totalReps},${s.avgFormScore},${escapedIssue},${s.repTarget || 10}\n`;
  }

  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `kinetiq_therapy_report_${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  showToast("Clinical summary CSV report downloaded successfully!");
}

// ============================================================================
// FPS & Performance Telemetry
// ============================================================================
function updateFpsMetrics() {
  state.frameCount++;
  const now = performance.now();
  const delta = now - state.lastFpsTimestamp;

  if (delta >= 400) {
    state.fps = Math.round((state.frameCount * 1000) / delta);
    elements.fpsVal.textContent = state.fps;
    state.frameCount = 0;
    state.lastFpsTimestamp = now;
  }
}

// ============================================================================
// Tab Navigation Switcher
// ============================================================================
function switchTab(tabId) {
  state.activeTab = tabId;

  if (tabId === "live") {
    elements.tabBtnLive.classList.add("active");
    elements.tabBtnTherapist.classList.remove("active");
    elements.viewLiveCoach.style.display = "grid";
    elements.viewTherapistSummary.style.display = "none";
  } else if (tabId === "therapist") {
    elements.tabBtnTherapist.classList.add("active");
    elements.tabBtnLive.classList.remove("active");
    elements.viewLiveCoach.style.display = "none";
    elements.viewTherapistSummary.style.display = "block";
    renderTherapistSummary();
  }
}

// ============================================================================
// UI Interactions & Event Handlers
// ============================================================================
function setupEventListeners() {
  // Tabs
  elements.tabBtnLive.addEventListener("click", () => switchTab("live"));
  elements.tabBtnTherapist.addEventListener("click", () => switchTab("therapist"));

  // Camera & Video
  elements.btnToggleCam.addEventListener("click", toggleCamera);
  elements.btnStartHero.addEventListener("click", startCamera);

  const btnRetryCamera = document.getElementById("btn-retry-camera");
  if (btnRetryCamera) {
    btnRetryCamera.addEventListener("click", startCamera);
  }

  const btnSampleDenied = document.getElementById("btn-sample-video-denied");
  if (btnSampleDenied) {
    btnSampleDenied.addEventListener("click", () => useSampleVideo());
  }

  if (elements.btnSampleVideo) {
    elements.btnSampleVideo.addEventListener("click", () => useSampleVideo());
  }
  if (elements.btnSampleVideoHero) {
    elements.btnSampleVideoHero.addEventListener("click", () => useSampleVideo());
  }
  elements.btnDemoMode.addEventListener("click", startDemoMode);

  if (elements.videoFileInput) {
    elements.videoFileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (file) {
        const fileUrl = URL.createObjectURL(file);
        useSampleVideo(fileUrl);
      }
    });
  }

  // Therapist Summary Actions
  if (elements.btnDownloadCsv) {
    elements.btnDownloadCsv.addEventListener("click", downloadReportCSV);
  }
  if (elements.btnSaveCurrentSession) {
    elements.btnSaveCurrentSession.addEventListener("click", saveCurrentSession);
  }
  if (elements.btnSeedSampleSessions) {
    elements.btnSeedSampleSessions.addEventListener("click", seedSampleSessions);
  }
  if (elements.btnClearSessions) {
    elements.btnClearSessions.addEventListener("click", clearAllSessions);
  }

  // Protocol Selection Change Event (Requirements 2, 7)
  elements.exerciseSelect.addEventListener("change", (e) => {
    setProtocol(e.target.value);
  });

  // Mirror, Overlays & Stage Controls
  elements.btnToggleMirror.addEventListener("click", () => {
    setMirror(!state.isMirrored);
  });

  elements.btnToggleSkeleton.addEventListener("click", () => {
    state.showSkeleton = !state.showSkeleton;
    elements.btnToggleSkeleton.classList.toggle("active", state.showSkeleton);
  });

  elements.btnToggleAngles.addEventListener("click", () => {
    state.showAngles = !state.showAngles;
    elements.btnToggleAngles.classList.toggle("active", state.showAngles);
  });

  // Video resize / loadedmetadata sync
  elements.video.addEventListener("loadedmetadata", syncCanvasSize);
  window.addEventListener("resize", syncCanvasSize);

  // Calibration Trigger
  if (elements.btnCalibrate) {
    elements.btnCalibrate.addEventListener("click", startCalibration);
  }

  // Debug Panel Toggles
  if (elements.btnToggleDebug) {
    elements.btnToggleDebug.addEventListener("click", toggleDebugPanel);
  }
  if (elements.btnCloseDebug) {
    elements.btnCloseDebug.addEventListener("click", toggleDebugPanel);
  }
}

function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  elements.toastContainer.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateX(20px)";
    toast.style.transition = "all 0.3s ease";
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

// Initialize application
setupEventListeners();
setProtocol("squat");
updateSquatHud(180);
renderRepHistory();
renderTherapistSummary();
initMediaPipePose();

// Expose on window for diagnostics, testing, and automated protocol verification
window.PROTOCOLS = PROTOCOLS;
window.setProtocol = setProtocol;
window.rebuildStatsPanel = rebuildStatsPanel;
window.updateSquatStateMachine = updateSquatStateMachine;
window.useSampleVideo = useSampleVideo;
window.saveCurrentSession = saveCurrentSession;
window.saveSessionToStorage = saveSessionToStorage;
window.getStoredSessions = getStoredSessions;
window.seedSampleSessions = seedSampleSessions;
window.clearAllSessions = clearAllSessions;
window.downloadReportCSV = downloadReportCSV;
window.switchTab = switchTab;
window.state = state;
window.onRepCompleted = onRepCompleted;
window.drawCustomSkeleton = drawCustomSkeleton;
window.startCamera = startCamera;
window.startCalibration = startCalibration;
window.finishCalibration = finishCalibration;
window.toggleDebugPanel = toggleDebugPanel;
window.calculate3DAngle = calculate3DAngle;
window.calculateSymmetry = calculateSymmetry;
window.startDemoMode = startDemoMode;
window.renderProtocolMetricsLive = renderProtocolMetricsLive;
window.updateStatsPanelDom = updateStatsPanelDom;
