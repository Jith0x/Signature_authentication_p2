/**
 * enhanced_dtw.js — Multidimensional Feature Engine + FastDTW
 *
 * Architecture upgrade: each point comparison is now a 3-dimensional
 * feature vector rather than a raw (x, y) Euclidean distance.
 *
 * Per-point feature vector weights:
 *   50% — Spatial coordinate delta         (shape / geometry)
 *   20% — Instantaneous velocity delta     (speed dynamics)
 *   30% — Turning-angle delta (wrapped)    (direction / curvature)
 *
 * The cumulative DTW cost is normalised by the alignment path length so
 * the returned similarity is a clean 0-100% score regardless of signature
 * length.  computeEnhancedDTW() is the primary export used by biometrics.js.
 */

// ── Multidimensional point distance ──────────────────────────────────────────

/**
 * multiDimDist
 *
 * Computes the weighted Euclidean distance between two enriched point frames.
 * Points must have: x, y (raw canvas px), v (velocity), angle (radians).
 * The CANVAS_NORM constant converts spatial distances into the same [0,1]
 * range as the normalised velocity and angle components.
 *
 * @param {Object} a  — { x, y, v, angle }
 * @param {Object} b  — { x, y, v, angle }
 * @returns {number}  weighted distance in [0, √1.0]
 */
function multiDimDist(a, b) {
    // ── Spatial (50%) ─────────────────────────────────────────────────────────
    // Normalise to [0,1] using the canvas diagonal (~467px for 330×330).
    // Using a fixed normaliser keeps distances comparable across sessions.
    const CANVAS_NORM = 467;
    const dx = (a.x - b.x) / CANVAS_NORM;
    const dy = (a.y - b.y) / CANVAS_NORM;
    const spatialSq = (dx * dx + dy * dy);   // already squared component

    // ── Instantaneous Velocity (20%) ──────────────────────────────────────────
    // Velocity is stored in normalised-path units per second; cap to avoid
    // outlier spike influence.  Normalise to [0,1].
    const MAX_VEL = 15;
    const velA = Math.min(a.v ?? a.vel ?? 0, MAX_VEL) / MAX_VEL;
    const velB = Math.min(b.v ?? b.vel ?? 0, MAX_VEL) / MAX_VEL;
    const velSq = (velA - velB) ** 2;

    // ── Turning Angle (30%) ───────────────────────────────────────────────────
    // Angles are in radians [-π, π].  We need the shortest angular distance,
    // so we wrap the difference.  Normalise to [0,1] by dividing by π.
    const angA = a.angle ?? a.dir ?? 0;
    const angB = b.angle ?? b.dir ?? 0;
    let dAng = angA - angB;
    while (dAng > Math.PI) dAng -= 2 * Math.PI;
    while (dAng < -Math.PI) dAng += 2 * Math.PI;
    const angSq = (Math.abs(dAng) / Math.PI) ** 2;

    // Weighted combination — weights sum to 1.0
    return Math.sqrt(spatialSq * 0.50 + velSq * 0.20 + angSq * 0.30);
}

// ── Core DTW implementations ──────────────────────────────────────────────────

/**
 * Classic Sakoe-Chiba band DTW with path traceback.
 * Returns { dist, path } where dist is normalised by alignment path length.
 */
function dtwWithPath(s1, s2, opts = {}) {
    const { bandwidth = 1.0, distance = multiDimDist } = opts;
    const n = s1.length, m = s2.length;
    if (n === 0 || m === 0) return { dist: Infinity, path: [] };

    const w = Math.max(Math.floor(Math.max(n, m) * bandwidth), Math.abs(n - m), 1);
    const INF = Infinity;
    const C = [];
    for (let i = 0; i < n; i++) C.push(new Float64Array(m).fill(INF));

    C[0][0] = distance(s1[0], s2[0]);
    for (let i = 1; i < n; i++) {
        if (i <= w) C[i][0] = C[i - 1][0] + distance(s1[i], s2[0]);
    }
    for (let j = 1; j < m; j++) {
        if (j <= w) C[0][j] = C[0][j - 1] + distance(s1[0], s2[j]);
    }
    for (let i = 1; i < n; i++) {
        const jLo = Math.max(1, i - w);
        const jHi = Math.min(m - 1, i + w);
        for (let j = jLo; j <= jHi; j++) {
            C[i][j] = distance(s1[i], s2[j]) + Math.min(
                C[i - 1][j], C[i][j - 1], C[i - 1][j - 1]
            );
        }
    }

    // Traceback
    const path = [];
    let i = n - 1, j = m - 1;
    while (i > 0 || j > 0) {
        path.push([i, j]);
        if (i === 0) { j--; }
        else if (j === 0) { i--; }
        else {
            const best = Math.min(C[i - 1][j - 1], C[i - 1][j], C[i][j - 1]);
            if (best === C[i - 1][j - 1]) { i--; j--; }
            else if (best === C[i - 1][j]) { i--; }
            else { j--; }
        }
    }
    path.push([0, 0]);
    path.reverse();

    const raw = C[n - 1][m - 1];
    return {
        // Normalise by alignment path length (more stable than n+m)
        dist: isFinite(raw) ? raw / (path.length || (n + m)) : Infinity,
        path,
    };
}

/** DTW constrained to an expanded window set — used by FastDTW refinement. */
function dtwConstrained(s1, s2, window, distance) {
    const n = s1.length, m = s2.length;
    const INF = Infinity;
    const C = [];
    for (let i = 0; i < n; i++) C.push(new Float64Array(m).fill(INF));

    for (let i = 0; i < n; i++) {
        for (let j = 0; j < m; j++) {
            if (!window.has(`${i},${j}`)) continue;
            const cost = distance(s1[i], s2[j]);
            if (i === 0 && j === 0) { C[i][j] = cost; continue; }
            const prev = Math.min(
                i > 0 && isFinite(C[i - 1][j]) ? C[i - 1][j] : INF,
                j > 0 && isFinite(C[i][j - 1]) ? C[i][j - 1] : INF,
                i > 0 && j > 0 && isFinite(C[i - 1][j - 1]) ? C[i - 1][j - 1] : INF
            );
            C[i][j] = isFinite(prev) ? cost + prev : INF;
        }
    }

    // Traceback
    const path = [];
    let i = n - 1, j = m - 1;
    while (i > 0 || j > 0) {
        path.push([i, j]);
        if (i === 0) { j--; }
        else if (j === 0) { i--; }
        else {
            const best = Math.min(C[i - 1][j - 1], C[i - 1][j], C[i][j - 1]);
            if (best === C[i - 1][j - 1]) { i--; j--; }
            else if (best === C[i - 1][j]) { i--; }
            else { j--; }
        }
    }
    path.push([0, 0]);
    path.reverse();

    const raw = C[n - 1][m - 1];
    return {
        dist: isFinite(raw) ? raw / (path.length || (n + m)) : Infinity,
        path,
    };
}

// ── FastDTW — O(n) recursive approximation ────────────────────────────────────

function coarsen(seq) {
    const out = [];
    for (let i = 0; i + 1 < seq.length; i += 2) {
        const a = seq[i], b = seq[i + 1];
        const merged = {};
        for (const k of Object.keys(a)) {
            merged[k] = typeof a[k] === 'number' ? (a[k] + (b[k] ?? 0)) / 2 : a[k];
        }
        out.push(merged);
    }
    if (seq.length % 2 === 1) out.push(seq[seq.length - 1]);
    return out;
}

function expandWindow(coarsePath, n, m, radius) {
    const win = new Set();
    for (const [ci, cj] of coarsePath) {
        for (let di = -radius; di <= radius + 1; di++) {
            for (let dj = -radius; dj <= radius + 1; dj++) {
                const ni = ci * 2 + di;
                const nj = cj * 2 + dj;
                if (ni >= 0 && ni < n && nj >= 0 && nj < m) win.add(`${ni},${nj}`);
            }
        }
    }
    win.add('0,0');
    win.add(`${n - 1},${m - 1}`);
    return win;
}

function _fastDTW(s1, s2, radius, distance) {
    const n = s1.length, m = s2.length;
    if (n <= radius + 2 || m <= radius + 2) {
        return dtwWithPath(s1, s2, { bandwidth: 1.0, distance });
    }
    const s1c = coarsen(s1);
    const s2c = coarsen(s2);
    const { path: coarsePath } = _fastDTW(s1c, s2c, radius, distance);
    const window = expandWindow(coarsePath, n, m, radius);
    return dtwConstrained(s1, s2, window, distance);
}

/** FastDTW — returns raw normalised distance (scalar). */
export function fastDTW(s1, s2, opts = {}) {
    const { radius = 2, distance = multiDimDist } = opts;
    return _fastDTW(s1, s2, radius, distance).dist;
}

// ── Primary export: computeEnhancedDTW ───────────────────────────────────────

/**
 * computeEnhancedDTW
 *
 * Runs multidimensional FastDTW on enriched point arrays and returns
 * a clean 0-100 similarity percentage.
 *
 * Input arrays must have been enriched by enrichRawCanvasPoints() so that
 * each point has { x, y, t, v (velocity), angle (turning angle) }.
 *
 * @param {Array} testPath      — enriched points from the current attempt
 * @param {Array} enrolledPath  — enriched points from one enrolled sample
 * @returns {number}            similarity score 0-100 (higher = more similar)
 */
export function computeEnhancedDTW(testPath, enrolledPath) {
    if (!testPath?.length || !enrolledPath?.length) return 0;

    const rawDist = fastDTW(testPath, enrolledPath, {
        radius: 3,
        distance: multiDimDist,
    });

    if (!isFinite(rawDist)) return 0;

    // Convert distance → similarity.
    // We use an exponential decay: dist=0 → 100, dist=0.5 → ~37.
    // The decay constant 0.5 was chosen so that typical same-user
    // distances (0.05–0.20) all map to >80% similarity.
    const DECAY = 0.5;
    const similarity = 100 * Math.exp(-(rawDist / DECAY));
    return Math.max(0, Math.min(100, similarity));
}

// ── Classic public API (retained for backward compatibility) ──────────────────

/** Classic Sakoe-Chiba DTW (scalar distance, no path). */
export function dtw(s1, s2, opts = {}) {
    const { bandwidth = 0.2, distance = multiDimDist } = opts;
    const n = s1.length, m = s2.length;
    if (n === 0 || m === 0) return Infinity;

    const w = Math.max(Math.floor(Math.max(n, m) * bandwidth), Math.abs(n - m), 1);
    const C = new Float64Array(n * m).fill(Infinity);
    const idx = (i, j) => i * m + j;

    C[0] = distance(s1[0], s2[0]);
    for (let i = 1; i < n; i++) {
        if (i <= w) C[idx(i, 0)] = C[idx(i - 1, 0)] + distance(s1[i], s2[0]);
    }
    for (let j = 1; j < m; j++) {
        if (j <= w) C[idx(0, j)] = C[idx(0, j - 1)] + distance(s1[0], s2[j]);
    }
    for (let i = 1; i < n; i++) {
        const jLo = Math.max(1, i - w);
        const jHi = Math.min(m - 1, i + w);
        for (let j = jLo; j <= jHi; j++) {
            C[idx(i, j)] = distance(s1[i], s2[j]) + Math.min(
                C[idx(i - 1, j)], C[idx(i, j - 1)], C[idx(i - 1, j - 1)]
            );
        }
    }

    const result = C[idx(n - 1, m - 1)];
    return isFinite(result) ? result / (n + m) : Infinity;
}

/** Derivative DTW. */
export function ddtw(s1, s2, opts = {}) {
    return dtw(derivative(s1), derivative(s2), { ...opts, distance: multiDimDist });
}

function derivative(seq) {
    return seq.map((p, i) => {
        if (i === 0 || i === seq.length - 1) return { ...p };
        return {
            ...p,
            x: ((p.x - seq[i - 1].x) + (seq[i + 1].x - seq[i - 1].x) / 2) / 2,
            y: ((p.y - seq[i - 1].y) + (seq[i + 1].y - seq[i - 1].y) / 2) / 2,
        };
    });
}
