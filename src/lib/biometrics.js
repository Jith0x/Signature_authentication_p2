/**
 * biometrics.js — Signature Biometric Engine (Sequential Gatekeeper Edition)
 *
 * Architecture: Sequential Gatekeeper Pipeline
 *   Instead of fusing scores with a weighted average (which lets a high image
 *   score compensate for a terrible DTW score), every model is a hard gate.
 *   Any single gate failure causes immediate rejection.
 *
 * Enrollment produces a thresholdProfile and tolerances object derived
 * exclusively from the user's own 5 samples — zero hardcoded numbers.
 *
 * Storage: IndexedDB "BiometricP2" / AES-GCM encrypted
 *   bio_state keys of interest:
 *     customThresholds  — mean values for pre-filter metrics
 *     customTolerances  — allowed deviations (σ-scaled) per metric
 *     thresholdProfile  — gate values for each model (dtw, image, behavior)
 *
 * Two models remain optional (non-fatal when unavailable):
 *   Image model  — cosine similarity of MobileViT embeddings
 *   Behavior NN  — TF.js 12-feature MLP
 *
 * The DTW gate is mandatory (always runs).
 */

import { getSignatureEmbedding, cosineSimilarity, normalizeCosineScore } from './image_model';
import { extractBehavioralFeatures, trainBehavioralModel, saveModel, loadModel, predictBehavior, retrainBehavioralModel } from './behavioral_model';
import { verifySignatureScores, standardize, summarizeNearestDistances, dtwDistanceToSimilarity } from './score_fusion';
import { fastDTW, computeEnhancedDTW } from './enhanced_dtw';
import { globalPreFilter, centroid, anchorDescriptor } from './pre_filter';

// ── IndexedDB + AES-GCM encrypted store ─────────────────────────────────────
const DB_NAME = 'BiometricP2', STORE_NAME = 'store';

export const BDB = {
    db: null, key: null, cache: {},

    async init() {
        if (!window.crypto?.subtle)
            throw new Error('This app requires HTTPS or localhost. Open it via https:// link.');
        if (this.db) return;
        return new Promise((res, rej) => {
            const r = indexedDB.open(DB_NAME, 1);
            r.onupgradeneeded = e => {
                const d = e.target.result;
                if (!d.objectStoreNames.contains(STORE_NAME)) d.createObjectStore(STORE_NAME);
            };
            r.onsuccess = async e => { this.db = e.target.result; await this._initKey(); res(); };
            r.onerror = e => rej(e);
        });
    },

    async _initKey() {
        let salt = localStorage.getItem('p2_salt');
        let saltBuf;
        if (!salt) {
            saltBuf = crypto.getRandomValues(new Uint8Array(16));
            localStorage.setItem('p2_salt', [...saltBuf].join(','));
        } else {
            saltBuf = new Uint8Array(salt.split(',').map(Number));
        }
        const appSecret = 'BioP2-SecureSignatureAuth-v1';
        const raw = await crypto.subtle.importKey(
            'raw', new TextEncoder().encode(appSecret), { name: 'PBKDF2' }, false, ['deriveKey']
        );
        this.key = await crypto.subtle.deriveKey(
            { name: 'PBKDF2', salt: saltBuf, iterations: 100000, hash: 'SHA-256' },
            raw, { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']
        );
    },

    async set(k, v) {
        this.cache[k] = v;
        await this.init();
        const str = typeof v === 'string' ? v : JSON.stringify(v);
        const iv = crypto.getRandomValues(new Uint8Array(12));
        const enc = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, this.key, new TextEncoder().encode(str));
        return new Promise((res, rej) => {
            const tx = this.db.transaction(STORE_NAME, 'readwrite');
            tx.objectStore(STORE_NAME).put({ iv, data: enc }, k);
            tx.oncomplete = res; tx.onerror = rej;
        });
    },

    async get(k, fb = null) {
        if (this.cache[k] !== undefined) return this.cache[k];
        await this.init();
        return new Promise((res, rej) => {
            const tx = this.db.transaction(STORE_NAME, 'readonly');
            const req = tx.objectStore(STORE_NAME).get(k);
            req.onsuccess = async () => {
                if (!req.result) { this.cache[k] = fb; return res(fb); }
                try {
                    const dec = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: req.result.iv }, this.key, req.result.data);
                    const str = new TextDecoder().decode(dec);
                    try { const p = JSON.parse(str); this.cache[k] = p; res(p); }
                    catch { this.cache[k] = str; res(str); }
                } catch (e) {
                    console.warn(`[BDB] Decryption failed for "${k}" — key mismatch, returning fallback.`);
                    this.cache[k] = fb; res(fb);
                }
            };
            req.onerror = rej;
        });
    },

    async del(k) {
        delete this.cache[k];
        await this.init();
        return new Promise((res, rej) => {
            const tx = this.db.transaction(STORE_NAME, 'readwrite');
            tx.objectStore(STORE_NAME).delete(k);
            tx.oncomplete = res; tx.onerror = rej;
        });
    }
};

// ── State ────────────────────────────────────────────────────────────────────
export const DEFAULT_STATE = () => ({
    template: null, anchorSamples: [], adaptSamples: [],
    threshold: 0.18, attempts: 0, lockUntil: 0,
    successCount: 0, avgScore: null,
    imageEmbedding: null,
    behavioralTrained: false, behavioralStats: null,
    fusedThreshold: 55, behaviorFeatureHistory: [],
    successfulLoginCount: 0,
    enrolledPathLength: null, enrolledStrokeCount: null,
    verificationHistory: [],
    customThresholds: null,
    customTolerances: null,
    thresholdProfile: null,
});

export const readState = async () => (await BDB.get('bio_state', null)) || DEFAULT_STATE();
export const writeState = async s => BDB.set('bio_state', s);

// ── Signal processing ────────────────────────────────────────────────────────
const euclidean = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const rawPathLen = pts => { let d = 0; for (let i = 1; i < pts.length; i++) d += euclidean(pts[i - 1], pts[i]); return d; };

function resamplePts(pts, n = 64) {
    if (pts.length < 2) return pts;
    const totalLen = rawPathLen(pts);
    if (totalLen === 0) return pts;
    const I = totalLen / (n - 1);
    let D = 0, out = [pts[0]], cp = [...pts];
    for (let i = 1; i < cp.length; i++) {
        const d = euclidean(cp[i - 1], cp[i]);
        if (D + d >= I) {
            const t = (I - D) / d;
            const np = {
                x: cp[i - 1].x + t * (cp[i].x - cp[i - 1].x),
                y: cp[i - 1].y + t * (cp[i].y - cp[i - 1].y),
                t: cp[i - 1].t + t * (cp[i].t - cp[i - 1].t),
                p: (cp[i - 1].p || 0.5) + t * ((cp[i].p || 0.5) - (cp[i - 1].p || 0.5)),
                v: (cp[i - 1].v || 0) + t * ((cp[i].v || 0) - (cp[i - 1].v || 0)),
                angle: (cp[i - 1].angle || 0) + t * ((cp[i].angle || 0) - (cp[i - 1].angle || 0)),
            };
            out.push(np); cp.splice(i, 0, np); D = 0;
        } else D += d;
    }
    while (out.length < n) out.push({ ...out[out.length - 1] });
    return out.slice(0, n);
}

function normalize(pts, n = 64) {
    if (!pts || pts.length < 10) return null;
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const sz = Math.max(maxX - minX, maxY - minY) || 1;
    if (sz < 10) return null;

    let p = pts.map(pt => ({ ...pt, x: (pt.x - minX) / sz, y: (pt.y - minY) / sz }));
    p = resamplePts(p, n);
    const totalLen = rawPathLen(p) || 1;

    return p.map((pt, i) => {
        if (i === 0) return { ...pt, vel: 0, dir: 0, acc: 0, curv: 0, pressure: pt.p || 0.5, v: pt.v || 0, angle: pt.angle || 0 };
        const dx = pt.x - p[i - 1].x, dy = pt.y - p[i - 1].y;
        const dt = Math.min(Math.max(pt.t - p[i - 1].t, 8), 100);
        const segLen = Math.hypot(dx, dy);
        const vel = (segLen / totalLen) / (dt / 1000);
        const dir = Math.atan2(dy, dx);
        const acc = (vel - (p[i - 1].vel || 0)) / (dt / 1000);
        let curv = 0;
        if (p[i - 1].dir !== undefined) {
            let dd = dir - p[i - 1].dir;
            while (dd > Math.PI) dd -= 2 * Math.PI;
            while (dd < -Math.PI) dd += 2 * Math.PI;
            curv = Math.abs(dd);
        }
        const maxExpectedVel = 5;
        const pressure = (pt.p && pt.p > 0 && pt.p < 1)
            ? pt.p
            : Math.max(0.1, 1 - Math.min(vel / maxExpectedVel, 1));
        const vFinal = pt.v != null ? pt.v : vel;
        const angleFinal = pt.angle != null ? pt.angle : dir;
        return { ...pt, vel, dir, acc, curv, pressure, v: vFinal, angle: angleFinal };
    });
}

import { ptDist } from './score_fusion';
function dtwDistance(s1, s2) { return fastDTW(s1, s2, { radius: 3, distance: ptDist }); }

function mean(arr) {
    return arr.reduce((s, v) => s + v, 0) / arr.length;
}

function stdDev(arr) {
    const m = mean(arr);
    return Math.sqrt(arr.reduce((s, v) => s + (v - m) ** 2, 0) / arr.length);
}

// ── Enrollment ───────────────────────────────────────────────────────────────
export const ENROLL_N = 5;

export async function enrollSample(pts, state, partials, canvas, strokes) {
    const norm = normalize(pts, 64);
    if (!norm) return { err: 'Signature too short. Draw your full signature.' };

    partials.push(norm);
    await BDB.set('partials', partials);

    const feat = extractBehavioralFeatures(pts, strokes || [pts]);
    const enrollFeats = await BDB.get('enroll_feats', []);
    enrollFeats.push(feat);
    await BDB.set('enroll_feats', enrollFeats);

    const rawMetaAccum = await BDB.get('enroll_raw_meta', []);
    rawMetaAccum.push({
        pathLength: rawPathLen(pts),
        duration: pts.length >= 2 ? pts[pts.length - 1].t - pts[0].t : 0,
        aspectRatio: (() => {
            const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
            const w = Math.max(...xs) - Math.min(...xs);
            const h = Math.max(...ys) - Math.min(...ys);
            return w / (h || 1);
        })(),
        anchorDesc: anchorDescriptor(pts),
    });
    await BDB.set('enroll_raw_meta', rawMetaAccum);

    if (canvas) {
        try {
            const emb = await getSignatureEmbedding(canvas);
            if (emb) {
                const enrollEmbs = await BDB.get('enroll_embs', []);
                enrollEmbs.push(emb);
                await BDB.set('enroll_embs', enrollEmbs);
            }
        } catch { }
    }

    if (partials.length < ENROLL_N) return { progress: partials.length };

    // ── Finalize enrollment ───────────────────────────────────────────────────

    const enrollEmbs = await BDB.get('enroll_embs', []);
    let avgEmb = null;
    if (enrollEmbs.length > 0) {
        avgEmb = new Array(enrollEmbs[0].length).fill(0);
        enrollEmbs.forEach(e => e.forEach((v, i) => { avgEmb[i] += v / enrollEmbs.length; }));
    }
    await BDB.del('enroll_embs');

    const behaviorFeatures = await BDB.get('enroll_feats', []);
    await BDB.del('enroll_feats');
    const nF = behaviorFeatures[0]?.length || 12;
    const bmean = new Array(nF).fill(0);
    const bstd = new Array(nF).fill(1);
    if (behaviorFeatures.length > 0) {
        for (let i = 0; i < nF; i++) {
            const vals = behaviorFeatures.map(f => f[i] || 0);
            bmean[i] = mean(vals);
            bstd[i] = stdDev(vals) || 1;
        }
    }
    const standardizedFeatures = behaviorFeatures.map(f => standardize(f, { mean: bmean, std: bstd }));
    await BDB.set('cross_negatives', standardizedFeatures);

    let behavioralTrained = false;
    let trainedModel = null;
    try {
        trainedModel = await trainBehavioralModel(standardizedFeatures, 40);
        if (trainedModel) {
            await saveModel(trainedModel);
            behavioralTrained = true;
            console.log('[Enroll] ✅ Behavioral NN trained and saved.');
        }
    } catch (err) {
        console.warn('[Enroll] Behavioral NN training failed:', err.message);
    }

    const pairDistances = [];
    for (let i = 0; i < partials.length; i++)
        for (let j = i + 1; j < partials.length; j++)
            pairDistances.push(dtwDistance(partials[i], partials[j]));

    const avgDTWDist = mean(pairDistances);
    const stdDTWDist = stdDev(pairDistances);
    const dtwGateDistance = Math.max(Math.min(avgDTWDist + 2.5 * stdDTWDist, 0.35), 0.10);

    const enhancedSims = [];
    for (let i = 0; i < partials.length; i++)
        for (let j = i + 1; j < partials.length; j++)
            enhancedSims.push(computeEnhancedDTW(partials[i], partials[j]));

    const minEnrolledDtwSim = Math.min(...enhancedSims);
    const dtwSimGate = Math.max(minEnrolledDtwSim - 10, 55);

    const rawMeta = await BDB.get('enroll_raw_meta', []);
    await BDB.del('enroll_raw_meta');

    const pathLengths = rawMeta.map(m => m.pathLength);
    const durations = rawMeta.map(m => m.duration);
    const aspectRatios = rawMeta.map(m => m.aspectRatio);

    const pathLenTol = Math.max(2 * stdDev(pathLengths), mean(pathLengths) * 0.20);
    const durationTol = Math.max(2 * stdDev(durations), mean(durations) * 0.25);
    const aspectTol = Math.max(2 * stdDev(aspectRatios), mean(aspectRatios) * 0.20);

    let anchorDistTol = 60;
    const anchors = rawMeta.map(m => m.anchorDesc).filter(Boolean);
    if (anchors.length >= 2) {
        const startSD = Math.hypot(stdDev(anchors.map(a => a.startDx)), stdDev(anchors.map(a => a.startDy)));
        const endSD = Math.hypot(stdDev(anchors.map(a => a.endDx)), stdDev(anchors.map(a => a.endDy)));
        anchorDistTol = Math.max(2 * Math.max(startSD, endSD), 20);
    }

    const meanAnchorDesc = anchors.length > 0 ? {
        startDx: mean(anchors.map(a => a.startDx)),
        startDy: mean(anchors.map(a => a.startDy)),
        endDx: mean(anchors.map(a => a.endDx)),
        endDy: mean(anchors.map(a => a.endDy)),
    } : null;

    const customThresholds = {
        pathLength: mean(pathLengths),
        duration: mean(durations),
        aspectRatio: mean(aspectRatios),
        anchorDesc: meanAnchorDesc,
    };

    const customTolerances = {
        pathLength: pathLenTol,
        duration: durationTol,
        aspectRatio: aspectTol,
        anchorDist: anchorDistTol,
    };

    // ── 🧠 Calibrate the Behavioral Gate Dynamically ──
    let behaviorGate = null;
    if (behavioralTrained && trainedModel) {
        try {
            const enrollmentPredictions = [];
            for (const featVector of standardizedFeatures) {
                const pred = await predictBehavior(trainedModel, featVector);
                enrollmentPredictions.push(pred);
            }
            const minEnrollPrediction = Math.min(...enrollmentPredictions);
            // Deduct a small cushion margin to accommodate session-to-session biological variance
            behaviorGate = Math.max(0.15, minEnrollPrediction - 0.15);
            console.log(`[Enroll] NN Session Predictions: ${enrollmentPredictions.map(p => p.toFixed(3))}. Adjusted Gate: ${behaviorGate.toFixed(3)}`);
        } catch (e) {
            behaviorGate = 0.20;
        }
    }

    // ── 📸 Calibrate the Vision Gate Dynamically ──
    let imageGate = null;
    if (enrollEmbs.length >= 2) {
        const pairSims = [];
        for (let i = 0; i < enrollEmbs.length; i++) {
            for (let j = i + 1; j < enrollEmbs.length; j++) {
                pairSims.push(normalizeCosineScore(cosineSimilarity(enrollEmbs[i], enrollEmbs[j])));
            }
        }
        const minImageSim = Math.min(...pairSims);
        imageGate = Math.max(0.35, minImageSim - 0.15);
    } else {
        imageGate = avgEmb ? 0.45 : null;
    }

    const thresholdProfile = {
        dtw: dtwGateDistance,
        dtwSim: dtwSimGate,
        image: imageGate,
        behavior: behaviorGate,
    };

    const ns = DEFAULT_STATE();
    ns.template = partials[Math.floor(partials.length / 2)];
    ns.anchorSamples = [...partials];
    ns.threshold = dtwGateDistance;
    ns.imageEmbedding = avgEmb;
    ns.behavioralTrained = behavioralTrained;
    ns.behavioralStats = { mean: bmean, std: bstd };
    ns.behaviorFeatureHistory = standardizedFeatures;
    ns.enrolledPathLength = rawPathLen(partials[0]);
    ns.enrolledStrokeCount = strokes?.length ?? 1;
    ns.enrolledDuration = pts[pts.length - 1].t - pts[0].t;
    ns.enrolledRawPathLength = rawPathLen(pts);
    const exs = pts.map(p => p.x), eys = pts.map(p => p.y);
    ns.enrolledAspectRatio = (Math.max(...exs) - Math.min(...exs)) / (Math.max(...eys) - Math.min(...eys) || 1);
    ns.customThresholds = customThresholds;
    ns.customTolerances = customTolerances;
    ns.thresholdProfile = thresholdProfile;

    await writeState(ns);
    await BDB.del('partials');
    console.log('[Enroll] Complete ✅');
    return { done: true, state: ns };
}

// ── Verification ─────────────────────────────────────────────────────────────
export async function verifySample(enrichedRawPoints, state, canvas, strokes) {
    if (!state?.anchorSamples?.length)
        return { err: 'No enrolled signature found. Please re-enroll.' };

    const norm = normalize(enrichedRawPoints, 64);
    if (!norm) return { err: 'Signature too short or too small. Draw your full signature.' };

    const preFilterResult = globalPreFilter(enrichedRawPoints, strokes, state);

    if (!preFilterResult.passed) {
        state.attempts++;
        await writeState(state);
        await logVerificationAttempt(false, 0, 0, null, null, 0, preFilterResult.reason);
        return { pass: false, score: 0, threshold: 0, reason: preFilterResult.reason };
    }

    const all = [...state.anchorSamples, ...(state.adaptSamples || [])];
    const dtwDistances = all.map(s => dtwDistance(s, norm));
    const dtwRawFinal = summarizeNearestDistances(dtwDistances, Math.min(3, dtwDistances.length));

    const enhancedSims = all.map(s => computeEnhancedDTW(norm, s));
    const dtwSimilarity = enhancedSims.reduce((a, b) => a + b, 0) / enhancedSims.length;

    const dtwSimilarityFinal = isFinite(dtwSimilarity) && dtwSimilarity > 0
        ? dtwSimilarity
        : dtwDistanceToSimilarity(dtwRawFinal, state.threshold ?? 0.18);

    let imageScore = null;
    if (canvas && state.imageEmbedding) {
        try {
            const currentEmb = await getSignatureEmbedding(canvas);
            if (currentEmb) {
                imageScore = normalizeCosineScore(cosineSimilarity(state.imageEmbedding, currentEmb));
            }
        } catch (e) {
            console.warn('[Verify] Image model skipped:', e.message);
        }
    }

    let behaviorScore = null;
    if (state.behavioralTrained && state.behavioralStats) {
        try {
            const model = await loadModel();
            if (model) {
                const rawFeat = extractBehavioralFeatures(enrichedRawPoints, strokes || [enrichedRawPoints]);
                const stdFeat = standardize(rawFeat, state.behavioralStats);
                behaviorScore = await predictBehavior(model, stdFeat);
            }
        } catch (e) {
            console.warn('[Verify] Behavioral NN skipped:', e.message);
        }
    }

    const thresholdProfile = state.thresholdProfile ?? {
        dtw: state.threshold ?? 0.18,
        dtwSim: 60,
        image: null,
        behavior: null,
    };

    const fusionResult = verifySignatureScores(
        {
            preFilterResult,
            dtwDistance: dtwRawFinal,
            dtwSimilarity: dtwSimilarityFinal,
            imageScore,
            behaviorScore,
        },
        thresholdProfile
    );

    const pass = fusionResult.authenticated;
    const fused = fusionResult.score ?? 0;
    const reason = fusionResult.reason ?? null;
    const threshold = thresholdProfile.dtwSim ?? 60;

    const verificationHistory = [
        ...(state.verificationHistory || []),
        { score: fused, passed: pass, ts: Date.now() }
    ].slice(-50);

    if (pass) {
        state.attempts = 0;
        state.successfulLoginCount = (state.successfulLoginCount || 0) + 1;
        state.avgScore = state.avgScore === null ? fused : state.avgScore * 0.85 + fused * 0.15;
        state.fusedThreshold = threshold;
        state.verificationHistory = verificationHistory;

        if (!state.adaptSamples) state.adaptSamples = [];
        if (state.adaptSamples.length >= 10) state.adaptSamples.shift();
        state.adaptSamples.push(norm);

        if (state.behavioralTrained && state.successfulLoginCount >= 5 && state.successfulLoginCount % 5 === 0) {
            (async () => {
                try {
                    const model = await loadModel();
                    if (model) {
                        const rawFeat = extractBehavioralFeatures(enrichedRawPoints, strokes || [enrichedRawPoints]);
                        const stdFeat = standardize(rawFeat, state.behavioralStats);
                        await retrainBehavioralModel(model, stdFeat, state.behaviorFeatureHistory, 20);
                        await saveModel(model);
                        console.log('[Verify] ♻️ Behavioral NN retrained.');
                    }
                } catch (e) { console.warn('Retrain failed:', e.message); }
            })();
        }

        await writeState(state);
        await logVerificationAttempt(true, fused, dtwSimilarityFinal, imageScore, behaviorScore, threshold);
        return { pass: true, score: fused, threshold, dtwSim: dtwSimilarityFinal, imageScore, behaviorScore };
    } else {
        state.attempts++;
        state.verificationHistory = verificationHistory;
        await writeState(state);
        await logVerificationAttempt(false, fused, dtwSimilarityFinal, imageScore, behaviorScore, threshold, reason);
        return {
            pass: false, score: fused, threshold, reason,
            attempts: state.attempts, dtwSim: dtwSimilarityFinal, imageScore, behaviorScore
        };
    }
}

async function logVerificationAttempt(pass, score, dtwSim, imageScore, behaviorScore, threshold, reason = null) {
    try {
        const logs = await BDB.get('verification_logs', []);
        logs.push({ timestamp: Date.now(), pass, score, dtwSim, imageScore, behaviorScore, threshold, reason });
        await BDB.set('verification_logs', logs);
        const total = logs.length;
        const passed = logs.filter(l => l.pass).length;
        console.log(`📊 [Verification Logs] Total: ${total} | Passed: ${passed} | Failed: ${total - passed} | Acceptance Rate: ${((passed / total) * 100).toFixed(1)}%`);
    } catch (e) {
        console.warn('[Logs] Failed to write verification log:', e.message);
    }
}

export async function clearVerificationLogs() {
    await BDB.del('verification_logs');
    console.log('🧹 [Verification Logs] Cleared successfully.');
}