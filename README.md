# Kinetiq — AI Physiotherapy & Movement Coach

Kinetiq is a real-time clinical biomechanics and physiotherapy coaching web application powered by MediaPipe Pose and 3D vector geometry. It provides instantaneous joint angle tracking, form validation, rep counting, and rehabilitation reporting directly in the browser with zero installation.

🔗 **Live Public Demo**: [https://gurucharan-v.github.io/Kinetiq/](https://gurucharan-v.github.io/Kinetiq/)  
🎥 **Project Walkthrough Video**: [Watch / Download kinetiq-demo-walkthrough.webm (GitHub Release v1.0.0)](https://github.com/Gurucharan-V/Kinetiq/releases/download/v1.0.0/kinetiq-demo-walkthrough.webm) — A complete manual-style walkthrough covering all 4 clinical protocols, live rep counting, 3D joint telemetry, calibration, and therapist clinical summary.

---

## Key Features

- **Real-Time 3D Biomechanics**: Computes joint angles from MediaPipe `worldLandmarks` (3D metric coordinates) using vector dot products clamped to $[-1, 1]$.
- **One Euro & EMA Smoothing**: Filters landmark coordinates and computed angles to eliminate jitter while maintaining responsive tracking.
- **4 Clinical Protocols**:
  1. **Squat Form & Flexion**: Three-phase state machine (Standing $\to$ Going Down $\to$ Up), depth target ($<100^\circ$), knee valgus check, torso lean angle, and rep-by-rep form scoring ($0-100$).
  2. **Bilateral Shoulder Abduction**: Arm-to-torso abduction angle, elbow straightness, bilateral symmetry difference, and shoulder-line tilt.
  3. **Spine & Posture Alignment**: Ear-shoulder-hip vertical alignment, forward head angle, shoulder level, pelvic tilt, and live posture score.
  4. **Full-Body Biomechanics**: Free tracking across all 33 anatomical landmarks with global bilateral symmetry.
- **High-Visibility Skeleton Overlay**: Color-codes problem joints in red and dims non-protocol limbs for clinical clarity.
- **Alignment Advisory Banner**: Clean, line-clamped single-issue advisory with gentle warning badges when joints are out of frame.
- **Therapist Clinical Summary**: Tracks session history, average form score, and primary biomechanical faults with interactive progress charts and CSV export.
- **No Build Step Required**: Built with vanilla HTML5, CSS3, and JavaScript — runs instantly on any static web server.

---

## Getting Started

1. Clone or download the repository:
   ```bash
   git clone https://github.com/Gurucharan-V/Kinetiq.git
   cd Kinetiq
   ```

2. Start any local web server:
   ```bash
   # Python
   python -m http.server 8080

   # Node.js (npx)
   npx serve .
   ```

3. Open `http://localhost:8080` in your browser.
4. Allow camera access, or click **"Use Sample Video"** to test tracking immediately without a webcam.

---

## Tech Stack

- **Computer Vision**: Google MediaPipe Tasks Vision (`PoseLandmarker`)
- **Biomechanics**: 3D Vector Math & OneEuro Smoothing Filter
- **UI & Layout**: Modern CSS Grid, Flexbox, Custom Properties, Tabular Numerics, and SVG / Canvas overlays
- **Storage & Reports**: `localStorage` session persistence and client-side CSV generation
