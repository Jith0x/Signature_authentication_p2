/**
 * pre_filter.js — Position-Independent Structural Pre-filter
 *
 * Architecture: Sequential Gatekeeper — Stage 0
 *
 * Instead of comparing raw screen coordinates (which break when the user
 * signs in a different area of the canvas), ALL spatial anchors are expressed
 * relative to the signature's own Center-of-Mass (centroid).  This makes every
 * check position-invariant: moving the signature left/right/up/down has zero
 * effect on any metric.
 *
 * Checks (in order, first failure returns immediately):
 *   1. strokeCount   — must match enrollment exactly
 *   2. pathLength    — variance against dynamically-calculated tolerance
 *   3. duration      — variance against dynamically-calculated tolerance
 *   4. aspectRatio   — variance against dynamically-calculated tolerance
 *   5. anchorPoints  — start & end points relative to centroid vs enrollment
 *
 * All tolerances come from the `tolerances` object stored in bio_state and
 * computed from the 5 enrollment samples.  No hardcoded thresholds anywhere.
 */

// ── Geometry helpers ──────────────────────────────────────────────────────────

/** Raw Euclidean path length in pixel space */
function rawPathLen(pts) {
    let d = 0;
    for (let i = 1; i < pts.length; i++)
        d += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    return d;
}

/**
 * Center-of-Mass (centroid) of a flat point array.
 * Returns { cx, cy }.
 */
export function centroid(pts) {
    if (!pts || pts.length === 0) return { cx: 0, cy: 0 };
    const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
    const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
    return { cx, cy };
}

/**
 * Anchor descriptor: start and end points expressed as offsets from centroid.
 * This makes the descriptor translation-invariant.
 */
export function anchorDescriptor(pts) {
    if (!pts || pts.length < 2) return null;
    const { cx, cy } = centroid(pts);
    return {
        startDx: pts[0].x - cx,
        startDy: pts[0].y - cy,
        endDx: pts[pts.length - 1].x - cx,
        endDy: pts[pts.length - 1].y - cy,
    };
}

/**
 * Aspect ratio of the bounding box of `pts`.
 * Returns width / height; returns 1 if degenerate.
 */
function aspectRatio(pts) {
    if (!pts || pts.length === 0) return 1;
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    const w = Math.max(...xs) - Math.min(...xs);
    const h = Math.max(...ys) - Math.min(...ys);
    return w / (h || 1);
}

// ── Main export ───────────────────────────────────────────────────────────────

/**
 * globalPreFilter
 *
 * @param {Array}  pts        — flat array of raw canvas points {x, y, t, ...}
 * @param {Array}  strokes    — array of per-stroke point arrays (for stroke count)
 * @param {Object} state      — bio_state from IndexedDB
 *   Required fields set during enrollment:
 *     state.enrolledStrokeCount   {number}
 *     state.customThresholds      {Object}  means (pathLength, duration, aspectRatio, anchorDesc)
 *     state.customTolerances      {Object}  allowed deviations (σ-based, per metric)
 *
 * @returns {{ passed: boolean, reason?: string }}
 */
export function globalPreFilter(pts, strokes, state) {
    // Not yet enrolled — pass through silently so enroll flow works
    if (!state?.customThresholds || !state?.customTolerances) {
        return { passed: true };
    }

    const th = state.customThresholds;   // means
    const tol = state.customTolerances;   // allowed deviations

    // ── 1. Stroke Count ───────────────────────────────────────────────────────
    const currentStrokes = strokes?.length ?? 1;
    const enrolledStrokes = state.enrolledStrokeCount ?? 1;
    if (currentStrokes !== enrolledStrokes) {
        const reason = `Wrong stroke count: got ${currentStrokes}, expected ${enrolledStrokes} (exact match required)`;
        console.log('[PreFilter] REJECTED —', reason);
        return { passed: false, reason };
    }

    // ── 2. Path Length ────────────────────────────────────────────────────────
    if (th.pathLength != null && tol.pathLength != null) {
        const currentLen = rawPathLen(pts);
        const deviation = Math.abs(currentLen - th.pathLength);
        if (deviation > tol.pathLength) {
            const pct = ((currentLen / th.pathLength) * 100).toFixed(1);
            const reason = `Path length out of range: ${pct}% of enrolled (tolerance ±${tol.pathLength.toFixed(1)}px)`;
            console.log('[PreFilter] REJECTED —', reason);
            return { passed: false, reason };
        }
    }

    // ── 3. Duration ───────────────────────────────────────────────────────────
    if (pts.length >= 2 && th.duration != null && tol.duration != null) {
        const currentDuration = pts[pts.length - 1].t - pts[0].t;
        const deviation = Math.abs(currentDuration - th.duration);
        if (deviation > tol.duration) {
            const pct = ((currentDuration / th.duration) * 100).toFixed(1);
            const reason = `Signing speed out of range: ${pct}% of enrolled duration (tolerance ±${tol.duration.toFixed(0)}ms)`;
            console.log('[PreFilter] REJECTED —', reason);
            return { passed: false, reason };
        }
    }

    // ── 4. Aspect Ratio ───────────────────────────────────────────────────────
    if (th.aspectRatio != null && tol.aspectRatio != null) {
        const currentAspect = aspectRatio(pts);
        const deviation = Math.abs(currentAspect - th.aspectRatio);
        if (deviation > tol.aspectRatio) {
            const reason = `Wrong proportions: aspect ${currentAspect.toFixed(2)} vs enrolled ${th.aspectRatio.toFixed(2)} (tolerance ±${tol.aspectRatio.toFixed(2)})`;
            console.log('[PreFilter] REJECTED —', reason);
            return { passed: false, reason };
        }
    }

    // ── 5. Centroid-Relative Anchor Points ────────────────────────────────────
    if (th.anchorDesc != null && tol.anchorDist != null) {
        const currentAnchor = anchorDescriptor(pts);
        if (currentAnchor && th.anchorDesc) {
            const startDist = Math.hypot(
                currentAnchor.startDx - th.anchorDesc.startDx,
                currentAnchor.startDy - th.anchorDesc.startDy
            );
            const endDist = Math.hypot(
                currentAnchor.endDx - th.anchorDesc.endDx,
                currentAnchor.endDy - th.anchorDesc.endDy
            );
            const maxAnchorDev = Math.max(startDist, endDist);
            if (maxAnchorDev > tol.anchorDist) {
                const reason = `Stroke shape mismatch: anchor deviation ${maxAnchorDev.toFixed(1)}px exceeds tolerance ${tol.anchorDist.toFixed(1)}px`;
                console.log('[PreFilter] REJECTED —', reason);
                return { passed: false, reason };
            }
        }
    }

    console.log('[PreFilter] PASSED ✅');
    return { passed: true };
}
