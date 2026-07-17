import { useState, useEffect, useRef } from 'react';
import { BDB, readState, enrollSample, verifySample, ENROLL_N } from './lib/biometrics';
import { loadImageModel } from './lib/image_model';
import { loadModel } from './lib/behavioral_model';
import SignatureCanvas from './components/SignatureCanvas';

// ─────────────────────────────────────────────────────────────────────────────
//  Just-In-Time Canvas Point Enricher
//
//  SignatureCanvas emits raw points with shape: { x, y, t, p, tx, ty }.
//  The DTW engine and behavioral model need two additional fields per point:
//    v     — instantaneous velocity (distance / elapsed time in seconds)
//    angle — turning angle in radians (atan2 of direction change)
//
//  This adapter runs in O(n) and is applied before every enrollSample /
//  verifySample call.  It never mutates the original array.
// ─────────────────────────────────────────────────────────────────────────────

/**
 * enrichRawCanvasPoints
 *
 * Takes the flat raw point array from sigRef.current.getRawPoints() and
 * attaches computed `v` (velocity, px/s) and `angle` (direction, radians)
 * fields to every point, calculated from the canvas's native `.t` timestamps.
 *
 * @param {Array<{x:number, y:number, t:number, p:number}>} rawPoints
 * @returns {Array<{x:number, y:number, t:number, p:number, v:number, angle:number}>}
 */
function enrichRawCanvasPoints(rawPoints) {
  if (!rawPoints || rawPoints.length === 0) return [];

  // First pass: compute direction vectors and instantaneous velocities
  const enriched = rawPoints.map((pt, i) => {
    if (i === 0) {
      return { ...pt, v: 0, angle: 0 };
    }

    const prev = rawPoints[i - 1];
    const dx   = pt.x - prev.x;
    const dy   = pt.y - prev.y;
    const dist = Math.hypot(dx, dy);
    // Clamp dt to [4ms, 200ms] to suppress outliers from stroke gaps
    const dt   = Math.max(Math.min(pt.t - prev.t, 200), 4);
    const v    = dist / (dt / 1000);   // px per second

    // atan2 gives the absolute direction of this segment
    const absAngle = Math.atan2(dy, dx);   // radians in (-π, π]

    return { ...pt, v, _absAngle: absAngle };
  });

  // Second pass: convert absolute angle → turning angle (delta between
  // consecutive segment directions, wrapped to (-π, π])
  for (let i = 1; i < enriched.length; i++) {
    const prevAngle = enriched[i - 1]._absAngle ?? 0;
    const currAngle = enriched[i]._absAngle ?? 0;
    let dAng = currAngle - prevAngle;
    while (dAng >  Math.PI) dAng -= 2 * Math.PI;
    while (dAng < -Math.PI) dAng += 2 * Math.PI;
    enriched[i].angle = dAng;
  }

  // Clean up the intermediate field
  for (const pt of enriched) delete pt._absAngle;

  return enriched;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Model status labels
// ─────────────────────────────────────────────────────────────────────────────
const MODEL_STATES = {
  idle:    { label: 'Idle',        color: '#64748b' },
  loading: { label: 'Loading…',    color: '#f59e0b' },
  ready:   { label: 'Ready ✓',     color: '#22c55e' },
  na:      { label: 'Unavailable', color: '#ef4444' },
};

export default function App() {
  const [appState,  setAppState]  = useState(null);
  const [partials,  setPartials]  = useState([]);
  const [status,    setStatus]    = useState({ msg: '', type: 'info' });
  const [phase,     setPhase]     = useState('loading'); // loading | enroll | verify
  const [imgModel,  setImgModel]  = useState('idle');
  const [nnModel,   setNnModel]   = useState('idle');
  const [verifyDetail, setVerifyDetail] = useState(null); // score breakdown
  const sigRef = useRef(null);

  // ── Boot ──────────────────────────────────────────────────────────────────
  useEffect(() => {
    (async () => {
      try {
        await BDB.init();
        const state = await readState();
        setAppState(state);

        const saved = await BDB.get('partials', []);
        setPartials(saved);

        if (state?.template) {
          setPhase('verify');
          setStatus({ msg: 'Draw your signature to unlock', type: 'info' });
        } else {
          setPhase('enroll');
          setStatus({ msg: `Sign ${saved.length + 1} of ${ENROLL_N} to set up`, type: 'info' });
        }

        // Load behavioral NN status (already trained from IndexedDB if enrolled)
        if (state?.behavioralTrained) {
          setNnModel('ready');
        } else {
          setNnModel('idle');
        }

        // Image model loads lazily — start it in background after boot
        setImgModel('loading');
        loadImageModel()
          .then(m => setImgModel(m ? 'ready' : 'na'))
          .catch(() => setImgModel('na'));

        // Pre-warm behavioral NN from IndexedDB
        loadModel()
          .then(m => { if (m) setNnModel('ready'); })
          .catch(() => {});

      } catch (err) {
        setStatus({ msg: `❌ ${err.message}`, type: 'error' });
        setPhase('error');
      }
    })();
  }, []);

  // ── Enroll / Verify ───────────────────────────────────────────────────────
  const handleAction = async () => {
    if (!sigRef.current) return;

    // ── JIT Enrichment ─────────────────────────────────────────────────────
    // Get raw points from the canvas's native API, then enrich them with
    // velocity (v) and turning angle (angle) before passing downstream.
    const rawPoints = sigRef.current.getRawPoints();
    if (rawPoints.length < 20) {
      setStatus({ msg: '✍️ Draw your full signature first', type: 'warn' });
      return;
    }
    const enrichedPoints = enrichRawCanvasPoints(rawPoints);
    // ── End JIT Enrichment ─────────────────────────────────────────────────

    try {
      if (phase === 'enroll') {
        // Training notification on final sample
        if (partials.length === ENROLL_N - 1) {
          setStatus({ msg: '🧠 Training AI models… please wait', type: 'info' });
          setNnModel('loading');
          await new Promise(r => setTimeout(r, 80));
        }

        const canvas  = sigRef.current.getCanvas();
        const strokes = sigRef.current.getStrokes();
        // Pass enriched points — biometrics.js receives v + angle fields
        const result  = await enrollSample(enrichedPoints, appState, partials, canvas, strokes);

        if (result.err) {
          setStatus({ msg: `❌ ${result.err}`, type: 'error' });
          return;
        }

        if (result.done) {
          const ns = await readState();
          setAppState(ns);
          setPartials([]);
          setPhase('verify');
          setNnModel(ns.behavioralTrained ? 'ready' : 'na');
          setStatus({ msg: '✅ Enrollment complete! Draw to verify.', type: 'ok' });
        } else {
          const p = await BDB.get('partials', []);
          setPartials(p);
          setStatus({ msg: `✓ Sample ${result.progress} of ${ENROLL_N} saved. Sign again!`, type: 'ok' });
          sigRef.current.clear();
        }

      } else if (phase === 'verify') {
        setStatus({ msg: '🔍 Verifying…', type: 'info' });
        setVerifyDetail(null);

        const canvas  = sigRef.current.getCanvas();
        const strokes = sigRef.current.getStrokes();
        // Pass enriched points to verifySample
        const result  = await verifySample(enrichedPoints, appState, canvas, strokes);

        if (result.err) {
          setStatus({ msg: `❌ ${result.err}`, type: 'error' });
          sigRef.current.clear();
          return;
        }

        const ns = await readState();
        setAppState(ns);

        if (result.pass) {
          setStatus({ msg: `🔓 Access Granted  (${Math.round(result.score)}% confidence)`, type: 'ok' });
        } else {
          setStatus({
            msg: result.reason
              ? `🔒 Access Denied: ${result.reason}`
              : `🔒 Access Denied  (${Math.round(result.score)}% confidence)`,
            type: 'error',
          });
        }

        setVerifyDetail({
          dtw:       result.dtwSim?.toFixed(1),
          image:     result.imageScore != null ? (result.imageScore * 100).toFixed(1) : 'N/A',
          behavior:  result.behaviorScore != null ? (result.behaviorScore * 100).toFixed(1) : 'N/A',
          fused:     result.score?.toFixed(1),
          threshold: result.threshold?.toFixed(1),
          pass:      result.pass,
          reason:    result.reason,
        });

        sigRef.current.clear();
      }
    } catch (e) {
      console.error(e);
      setStatus({ msg: `❌ ${e.message}`, type: 'error' });
    }
  };

  // ── Reset all data ────────────────────────────────────────────────────────
  const resetAll = () => {
    if (!window.confirm('Delete all signature data and re-enroll?')) return;
    localStorage.removeItem('p2_salt');
    const req = indexedDB.deleteDatabase('BiometricP2');
    const go  = () => window.location.reload();
    req.onsuccess = go; req.onerror = go; req.onblocked = go;
    setTimeout(go, 800);
  };

  // ── Render ────────────────────────────────────────────────────────────────
  if (phase === 'loading') {
    return (
      <div className="phone">
        <div className="loading-screen">
          <div className="loading-spinner" />
          <p>⚡ Preparing Secure Environment…</p>
        </div>
      </div>
    );
  }

  const enrollStep = phase === 'enroll' ? partials.length + 1 : null;
  const btnLabel   = phase === 'enroll'
    ? `💾 Save Signature ${enrollStep} of ${ENROLL_N}`
    : '🔓 Verify Signature';

  return (
    <div className="phone">
      {/* Status bar */}
      <div className="status-bar">
        <span>9:41</span>
        <div className="notch" />
        <div className="icons">
          <span>▲▲▲</span>
          <span>WiFi</span>
          <span>🔋</span>
        </div>
      </div>

      <div className="app-container">

        {/* Header */}
        <div className="header">
          <div>
            <h1>{phase === 'enroll' ? '📝 Setup' : '🔐 Signature Lock'}</h1>
            <p className="subtitle">
              {phase === 'enroll'
                ? `Step ${enrollStep} of ${ENROLL_N} — draw your signature`
                : 'Draw your signature below'}
            </p>
          </div>
        </div>

        {/* Progress dots (enroll only) */}
        {phase === 'enroll' && (
          <div className="progress-dots">
            {Array.from({ length: ENROLL_N }).map((_, i) => (
              <div
                key={i}
                className={`dot ${i < partials.length ? 'done' : i === partials.length ? 'active' : ''}`}
              />
            ))}
          </div>
        )}

        {/* Canvas — 100% untouched */}
        <SignatureCanvas ref={sigRef} />

        {/* Status */}
        <div className={`status-pill ${status.type}`}>{status.msg || '\u00a0'}</div>

        {/* Score breakdown (after verify) */}
        {verifyDetail && (
          <div className="score-breakdown">
            <div className="score-row">
              <span>DTW Match</span>
              <span className="score-val">{verifyDetail.dtw}%</span>
            </div>
            <div className="score-row">
              <span>📸 Vision AI</span>
              <span className="score-val">{verifyDetail.image === 'N/A' ? 'N/A' : `${verifyDetail.image}%`}</span>
            </div>
            <div className="score-row">
              <span>🧠 Behavior NN</span>
              <span className="score-val">{verifyDetail.behavior === 'N/A' ? 'N/A' : `${verifyDetail.behavior}%`}</span>
            </div>
            <div className={`score-row total ${verifyDetail.pass ? 'pass' : 'fail'}`}>
              <span>Final Score</span>
              <span className="score-val">{verifyDetail.fused}% (need {verifyDetail.threshold}%)</span>
            </div>
            {!verifyDetail.pass && verifyDetail.reason && (
              <div className="score-row" style={{ opacity: 0.7, fontSize: '0.75em' }}>
                <span>Reason</span>
                <span className="score-val" style={{ textAlign: 'right', maxWidth: '65%' }}>{verifyDetail.reason}</span>
              </div>
            )}
          </div>
        )}

        {/* AI model status */}
        <div className="model-bar">
          <div className="model-chip">
            <span className="model-dot" style={{ background: MODEL_STATES[imgModel].color }} />
            <span>Vision AI</span>
            <span className="model-status">{MODEL_STATES[imgModel].label}</span>
          </div>
          <div className="model-chip">
            <span className="model-dot" style={{ background: MODEL_STATES[nnModel].color }} />
            <span>Behavior NN</span>
            <span className="model-status">{MODEL_STATES[nnModel].label}</span>
          </div>
        </div>

        {/* Storage info */}
        <div className="storage-info">
          🔒 Stored in: <strong>IndexedDB "BiometricP2"</strong> · AES-256-GCM encrypted · key in localStorage
        </div>

        {/* Buttons */}
        <div className="btn-row">
          <button className="btn btn-primary" onClick={handleAction}>{btnLabel}</button>
          <button className="btn btn-secondary" onClick={() => sigRef.current?.clear()}>Clear</button>
        </div>

        <div style={{ textAlign: 'center', marginTop: 12 }}>
          <button className="btn-reset" onClick={resetAll}>Reset &amp; Re-enroll</button>
        </div>

      </div>
    </div>
  );
}
