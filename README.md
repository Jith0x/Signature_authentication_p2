# BioP2: Hybrid Online Signature Verification System

BioP2 is a **prototype browser-based signature authentication system** that combines **Dynamic Time Warping (DTW)**, **Behavioral Biometrics**, and **Machine Learning-Based Similarity Analysis** using Siamese Neural Networks. Built with React and Vite, it runs entirely in the browser with offline-first capabilities.

> **Note**: This is a **research prototype** for academic purposes. It demonstrates advanced biometric concepts but is not production-ready for security-critical applications.

![License](https://img.shields.io/badge/license-ISC-blue)
![Frontend](https://img.shields.io/badge/frontend-React%20%2B%20Vite-61dafb)
![AI](https://img.shields.io/badge/AI-TensorFlow.js-orange)
![Testing](https://img.shields.io/badge/testing-Jest%20%7C%20Playwright-green)
![Status](https://img.shields.io/badge/status-Prototype-yellow)

## Overview

BioP2 implements a **hybrid biometric authentication architecture** that fuses multiple verification signals:

- **Global Pre-Filter**: High-impact check on signing duration, stroke counts, path length, and aspect ratios to catch easy forgeries instantly.
- **Mathematical Matching**: DTW (Dynamic Time Warping) on normalized stroke coordinates.
- **Behavioral Biometrics**: Multi-feature analysis of stroke speed, curvature, timing, and pressure dynamics.
- **Decision Fusion**: Multi-factor decision fusion with adaptive thresholding calibrated to user-specific variance.

The system captures signatures through a canvas-based interface, stores enrollment samples locally using encrypted IndexedDB, and evaluates future attempts using adaptive thresholding with confidence calibration.

**Implementation Status**: This is a **student research prototype** demonstrating biometric concepts.

## Key Features

### Core Authentication
- **Global Pre-Filter**: Catch speed, stroke count, size, and aspect ratio discrepancies before DTW runs.
- **DTW Matching**: Dynamic Time Warping on normalized stroke coordinates.
- **Behavioral Neural Network**: TensorFlow.js model training on 12-dimensional stroke dynamics (speed, curvature, pressure).
- **User-Specific Thresholding**: Calibrated to the variance of pairwise enrollment distances.
- **Secure Storage**: AES-GCM encrypted IndexedDB for local template protection.
- **Session Logging**: Verification logs to compute GAR/FAR and keep track of authentication analytics.

## Tech Stack

- Frontend: React 19, Vite
- Machine learning: TensorFlow.js
- Storage: IndexedDB and local browser storage
- Tooling: ESLint

## Project Structure

```text
src/
├── App.jsx                     # Main application flow & UI
├── components/
│   └── SignatureCanvas.jsx     # Canvas-based signature input
└── lib/
    ├── pre_filter.js           # Global signature pre-filter
    ├── behavioral_model.js     # Behavioral feature extraction and BNN
    ├── biometrics.js           # Biometric orchestration, encryption, & logs
    ├── image_model.js          # Offline visual signature analysis (canvas histogram)
    ├── score_fusion.js         # Decision fusion & adaptive thresholds
    └── enhanced_dtw.js         # FastDTW matching logic
public/
└── service_worker.js           # Offline support (unregistered in index.html)
```

## Getting Started

### Prerequisites

- Node.js 18 or later recommended
- npm

### Installation

```bash
git clone https://github.com/Krishna27-art/Signature_authentication_system.git
cd Signature_authentication_system
npm install
```

### Run the Application

```bash
npm run dev
```

After the development server starts, open the local Vite URL shown in your terminal.

## Available Scripts

```bash
npm run dev         # Start development server
npm run build       # Create production build
npm run preview     # Preview production build locally
npm run lint        # Run ESLint
npm run test        # Run Jest unit tests
npm run test:e2e    # Run Playwright end-to-end tests
npm run test:e2e:ui # Open Playwright UI mode
npm run test:report # Open Playwright test report
```

## How It Works

### System Architecture

```
Canvas Input
      ↓
Point Capture (pointer events)
      ↓
Preprocessing
      ↓
Feature Extraction (12 biometric features)
      ↓
 ┌──────────────────┐
 │ DTW Matching     │ ← Mathematical sequence alignment
 └──────────────────┘
      +
 ┌──────────────────┐
 │ Behavioral AI    │ ← Temporal dynamics analysis
 └──────────────────┘
      +
 ┌──────────────────┐
 │ Siamese Network  │ ← ML-based similarity comparison
 └──────────────────┘
      +
 ┌──────────────────┐
 │ Forgery Detector │ ← Synthetic attack pattern recognition
 └──────────────────┘
      ↓
Score Fusion (weighted combination)
      ↓
Adaptive Thresholding (confidence-calibrated)
      ↓
Authentication Decision
```

### 1. Enrollment

The user provides **7 signature samples** (increased from 5 for better accuracy). The system:

- Filters out tiny strokes (dots, accidental taps)
- Normalizes coordinates for scale independence
- Extracts 12-dimensional behavioral features
- Trains behavioral model on genuine samples with synthetic negatives
- Computes mean profile and tolerance ranges
- Stores encrypted biometric data in IndexedDB

### 2. Verification

When a new signature is submitted, the system performs:

- **DTW Matching**: Sequence alignment using normalized trajectories
- **Behavioral Analysis**: Velocity, acceleration, pressure, curvature, angular velocity
- **Siamese Comparison**: Neural network-based embedding similarity
- **Forgery Detection**: Pattern recognition against synthetic attack types
- **Score Fusion**: Weighted combination (DTW 65%, Image 17.5%, Behavior 17.5%)
- **Adaptive Thresholding**: Confidence-calibrated based on score stability

### 3. Decision Making

The system uses:

- **Cold-start threshold**: 68 (lowered from 80 for first-time users)
- **Adaptive range**: 65-88 based on user performance history
- **Confidence calibration**: Adjusts threshold based on score stability
- **Behavioral model maturity**: Activates after 25 successful logins

## Testing

This repository includes both unit and browser-based test coverage:

- `Jest` validates core logic and utility behavior
- `Playwright` verifies end-to-end flows
- `test_harness.html` provides a browser-based synthetic testing interface

## Security Notes

This project is a **student research prototype** for demonstrating biometric authentication concepts. It is **not production-ready** and should not be used for security-critical applications.

**Known Limitations:**
- **Browser ML Limitations**: TensorFlow.js has performance and memory constraints compared to server-side ML
- **No Real Datasets**: Evaluation uses synthetic data; real benchmark datasets (SVC2004, SigComp) are not included
- **Prototype Implementations**: Many advanced features (Transformers, federated learning, adversarial defenses) are prototype implementations requiring further development
- **Mobile Hardware**: Mobile sensor integration is experimental and requires device-specific testing
- **No Hardware Security**: Lacks secure enclave, TPM, or hardware-backed biometric protection
- **Continuous Learning Risks**: Online adaptation could potentially learn forged signatures without proper safeguards

**For Production Use:**
- Server-side security review
- Threat modeling and penetration testing
- Formal biometric performance evaluation on real datasets
- Hardware-backed security integration
- Regulatory compliance review (GDPR, biometric data protection laws)

## Repository

- GitHub: https://github.com/Krishna27-art/Signature_authentication_system
- Issues: https://github.com/Krishna27-art/Signature_authentication_system/issues

## License

This project is licensed under the ISC License.
