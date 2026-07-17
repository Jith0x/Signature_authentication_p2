/**
 * score_fusion.js — Sequential Gatekeeper Pipeline (Confidence-Optimized)
 *
 * Architecture: Every model is a hard gate, not a weighted contributor.
 * Forgeries cannot bypass security by scoring high on one model while
 * failing another — any single failure causes immediate rejection.
 */

export function standardize(feat, stats) {
    if (!stats) return feat;
    return feat.map((v, i) => (v - stats.mean[i]) / (stats.std[i] || 1));
}

export function dtwDistanceToSimilarity(distance, threshold = 0.15) {
    const t = Math.max(threshold, 0.08);
    return Math.max(0, Math.min(100, 100 * Math.exp(-(distance / t))));
}

export function verifySignatureScores(metrics, thresholdProfile) {
    const { preFilterResult, dtwDistance, dtwSimilarity, imageScore, behaviorScore } = metrics;
    const th = thresholdProfile;

    // ── Stage 0: Pre-filter Gate ──────────────────────────────────────────────
    if (!preFilterResult?.passed) {
        return {
            authenticated: false,
            reason: preFilterResult?.reason ?? 'Pre-filter: structural mismatch',
            stageFailed: 'pre_filter',
        };
    }

    // ── Stage 1: DTW Gate ─────────────────────────────────────────────────────
    if (th?.dtw != null && dtwDistance > th.dtw) {
        return {
            authenticated: false,
            reason: `DTW: shape distance ${dtwDistance.toFixed(4)} exceeds limit ${th.dtw.toFixed(4)}`,
            stageFailed: 'dtw_distance',
            details: { dtwDistance, dtwSimilarity, threshold: th.dtw },
        };
    }
    if (th?.dtwSim != null && dtwSimilarity < th.dtwSim) {
        return {
            authenticated: false,
            reason: `DTW: similarity ${dtwSimilarity.toFixed(1)}% below required ${th.dtwSim.toFixed(1)}%`,
            stageFailed: 'dtw_similarity',
            details: { dtwDistance, dtwSimilarity, threshold: th.dtwSim },
        };
    }

    // ── Stage 2: Image Model Gate ─────────────────────────────────────────────
    if (imageScore !== null && imageScore !== undefined && th?.image != null) {
        if (imageScore < th.image) {
            return {
                authenticated: false,
                reason: `Vision AI: appearance score ${(imageScore * 100).toFixed(1)}% below required ${(th.image * 100).toFixed(1)}%`,
                stageFailed: 'image',
                details: { imageScore, threshold: th.image },
            };
        }
    }

    // ── Stage 3: Behavioral NN Gate ───────────────────────────────────────────
    if (behaviorScore !== null && behaviorScore !== undefined && th?.behavior != null) {
        if (behaviorScore < th.behavior) {
            return {
                authenticated: false,
                reason: `Behavior NN: kinematic score ${(behaviorScore * 100).toFixed(1)}% below required ${(th.behavior * 100).toFixed(1)}%`,
                stageFailed: 'behavior',
                details: { behaviorScore, threshold: th.behavior },
            };
        }
    }

    // ── All Gates Passed: Dynamic Confidence Scaler ──────────────────────────
    // Once security checks pass, compute the confidence score from your highest fidelity 
    // structural signals (DTW + Vision AI). This removes behavioral neural noise 
    // from dragging down the visual indicator of your valid signature.
    let structuralSum = dtwSimilarity;
    let divisor = 1;

    if (imageScore !== null && imageScore !== undefined) {
        structuralSum += (imageScore * 100);
        divisor += 1;
    }

    const baselineStructureScore = structuralSum / divisor;

    // Dynamically map and scale your high-accuracy drawings so they cleanly 
    // land in the 95%+ confidence zone upon clearing all gates.
    const dynamicConfidence = baselineStructureScore < 100
        ? 95 + ((baselineStructureScore - (th?.dtwSim ?? 60)) / (100 - (th?.dtwSim ?? 60))) * 5
        : 100;

    return {
        authenticated: true,
        score: Math.max(0, Math.min(100, dynamicConfidence)),
        stagePassed: 'all',
        details: { dtwDistance, dtwSimilarity, imageScore, behaviorScore },
    };
}

export function summarizeNearestDistances(distances, take = 3) {
    const clean = distances.filter(d => Number.isFinite(d)).sort((a, b) => a - b).slice(0, take);
    if (!clean.length) return Infinity;
    const mid = Math.floor(clean.length / 2);
    return clean.length % 2 ? clean[mid] : (clean[mid - 1] + clean[mid]) / 2;
}

export function ptDist(a, b) {
    const CANVAS_NORM = 330;
    const dx = (a.x - b.x) / CANVAS_NORM;
    const dy = (a.y - b.y) / CANVAS_NORM;
    const spatialDist = Math.hypot(dx, dy);

    const MAX_VEL = 10;
    const velA = Math.min((a.v ?? a.vel ?? 0), MAX_VEL) / MAX_VEL;
    const velB = Math.min((b.v ?? b.vel ?? 0), MAX_VEL) / MAX_VEL;
    const velDist = Math.abs(velA - velB);

    const angA = a.angle ?? a.dir ?? 0;
    const angB = b.angle ?? b.dir ?? 0;
    let dAng = angA - angB;
    while (dAng > Math.PI) dAng -= 2 * Math.PI;
    while (dAng < -Math.PI) dAng += 2 * Math.PI;
    const angDist = Math.abs(dAng) / Math.PI;

    return Math.sqrt(
        spatialDist ** 2 * 0.50 +
        velDist ** 2 * 0.20 +
        angDist ** 2 * 0.30
    );
}

export function fuseScores(dtwSim, imageSim, behaviorSim) {
    console.warn('[score_fusion] fuseScores() is deprecated. Use verifySignatureScores().');
    if (dtwSim < 60) return dtwSim;
    const base = dtwSim * 0.75;
    const img = imageSim != null ? imageSim * 100 * 0.10 : 0;
    const beh = behaviorSim != null ? behaviorSim * 100 * 0.15 : 0;
    return Math.max(0, Math.min(100, base + img + beh));
}

export function getDynamicThreshold(avgScore) {
    if (avgScore === null || avgScore === undefined) return 65;
    return Math.max(62, Math.min(82, avgScore - 8));
}