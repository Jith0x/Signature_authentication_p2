/**
 * behavioral_model.js — Enhanced Behavioral Model
 *
 * Key improvements:
 * 1. Negative samples are clearly different from real samples (3 impostor types)
 * 2. Training epochs: 40 for initial training, 20 for retraining
 * 3. Model upgraded: 12 input features (removed noisy entropy/rhythm)
 * 4. predictBehavior returns 0.5 (neutral) if model not loaded
 */

import * as tf from '@tensorflow/tfjs';
import { BDB } from './biometrics';

let cachedBehaviorModel = null;
const MODEL_URL = 'indexeddb://behavioral-model';

export async function loadModel() {
    if (cachedBehaviorModel) return cachedBehaviorModel;
    try {
        cachedBehaviorModel = await tf.loadLayersModel(MODEL_URL);
        return cachedBehaviorModel;
    } catch {
        return null;
    }
}

export async function saveModel(model) {
    cachedBehaviorModel = model;
    await model.save(MODEL_URL);
}

const FEATURE_DIM = 12;

function createModel() {
    const model = tf.sequential();
    model.add(tf.layers.dense({ units: 32, activation: 'relu', inputShape: [FEATURE_DIM] }));
    model.add(tf.layers.batchNormalization());
    model.add(tf.layers.dropout({ rate: 0.25 }));
    model.add(tf.layers.dense({ units: 16, activation: 'relu' }));
    model.add(tf.layers.dropout({ rate: 0.1 }));
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
    model.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    });
    return model;
}

/**
 * Extract behavioral features from raw points.
 *
 * 12 features:
 *  [0]  strokeCount
 *  [1]  avgSpeed
 *  [2]  speedVariation
 *  [3]  totalTime (s)
 *  [4]  directionChanges
 *  [5]  avgCurvature
 *  [6]  aspectRatio
 *  [7]  penLiftCount
 *  [8]  avgPressure
 *  [9]  pressureVariance
 *  [10] avgStrokeDuration (s)
 *  [11] meanAngularVelocity
 */
export function extractBehavioralFeatures(points, strokes) {
    if (!points || points.length < 2) return new Array(FEATURE_DIM).fill(0);

    const allStrokes   = strokes && strokes.length ? strokes : [points];
    const strokeCount  = allStrokes.length;
    const totalTime    = Math.max(points[points.length - 1].t - points[0].t, 1);

    const speeds = [];
    const pressures = [];
    const angularVelocities = [];
    let pathLength       = 0;
    let directionChanges = 0;
    let curvatureAccum   = 0;
    let curvatureCount   = 0;
    let prevDir          = null;
    let prevSpeed        = 0;

    for (let i = 1; i < points.length; i++) {
        const prev = points[i - 1], curr = points[i];
        const dt   = Math.max(curr.t - prev.t, 1);
        const dx   = curr.x - prev.x, dy = curr.y - prev.y;
        const dist = Math.hypot(dx, dy);
        const dir  = Math.atan2(dy, dx);
        const spd  = dist / dt;
        const pressure = curr.p || 0.5;

        pathLength += dist;
        speeds.push(spd);
        pressures.push(pressure);

        if (prevDir !== null) {
            const delta = Math.atan2(Math.sin(dir - prevDir), Math.cos(dir - prevDir));
            angularVelocities.push(Math.abs(delta) / dt);
            curvatureAccum += Math.abs(delta);
            curvatureCount++;
            if (Math.abs(delta) > Math.PI / 6) directionChanges++;
        }
        prevDir = dir;
        prevSpeed = spd;
    }

    const meanSpeed    = speeds.reduce((s, v) => s + v, 0) / Math.max(speeds.length, 1);
    const avgSpeed     = pathLength / totalTime;
    const speedVar     = Math.sqrt(speeds.reduce((s, v) => s + (v - meanSpeed) ** 2, 0) / Math.max(speeds.length, 1));
    const avgCurvature = curvatureAccum / Math.max(curvatureCount, 1);
    const penLiftCount = Math.max(strokeCount - 1, 0);

    const meanPressure = pressures.reduce((s, v) => s + v, 0) / Math.max(pressures.length, 1);
    const pressureVar  = Math.sqrt(pressures.reduce((s, v) => s + (v - meanPressure) ** 2, 0) / Math.max(pressures.length, 1));

    const meanAngularVel = angularVelocities.length > 0
        ? angularVelocities.reduce((s, v) => s + v, 0) / angularVelocities.length
        : 0;

    const strokeDuration = allStrokes.reduce((sum, stroke) => {
        if (stroke.length < 2) return sum;
        return sum + (stroke[stroke.length - 1].t - stroke[0].t);
    }, 0) / Math.max(allStrokes.length, 1);

    const xs = points.map(p => p.x), ys = points.map(p => p.y);
    const width  = Math.max(...xs) - Math.min(...xs) || 1;
    const height = Math.max(...ys) - Math.min(...ys) || 1;
    const aspectRatio = width / height;

    return [
        strokeCount,
        avgSpeed,
        speedVar,
        totalTime / 1000,
        directionChanges,
        avgCurvature,
        aspectRatio,
        penLiftCount,
        meanPressure,
        pressureVar,
        strokeDuration / 1000,
        meanAngularVel
    ];
}

function generateNegativeSample(base) {
    const type = Math.floor(Math.random() * 3);
    const d = base.length;

    if (type === 0) {
        const speedFactor = Math.random() > 0.5 ? 3.0 + Math.random() * 2 : 0.1 + Math.random() * 0.3;
        const neg = [...base];
        neg[1] = base[1] * speedFactor;
        neg[2] = base[2] * (0.2 + Math.random());
        neg[3] = base[3] * speedFactor;
        neg[4] = Math.max(0, base[4] + Math.round((Math.random() - 0.5) * 15));
        neg[5] = base[5] * (0.2 + Math.random() * 2);
        return neg;
    } else if (type === 1) {
        const extraStrokes = Math.floor(Math.random() * 4) + 1;
        const neg = [...base];
        neg[0] = Math.max(1, base[0] + (Math.random() > 0.5 ? extraStrokes : -Math.min(extraStrokes, base[0] - 1)));
        neg[1] = base[1] * (0.7 + Math.random() * 0.6);
        neg[2] = base[2] * (0.5 + Math.random());
        neg[3] = base[3] * (0.6 + Math.random() * 0.8);
        neg[6] = base[6] * (0.4 + Math.random() * 1.2);
        neg[7] = Math.max(0, base[7] + (Math.random() > 0.5 ? extraStrokes : -1));
        return neg;
    } else {
        const neg = new Array(d).fill(0).map(() => Math.random());
        neg[0] = Math.max(1, Math.round(1 + Math.random() * 5));
        neg[1] = Math.random() * 2.0;
        neg[2] = Math.random() * 0.8;
        neg[3] = 0.5 + Math.random() * 5;
        neg[4] = Math.floor(Math.random() * 40);
        neg[5] = Math.random() * 1.5;
        neg[6] = 0.3 + Math.random() * 2.5;
        neg[7] = Math.floor(Math.random() * 4);
        return neg;
    }
}

async function createTrainingSet(enrollmentFeatures) {
    const xPos = enrollmentFeatures.filter(f => Array.isArray(f) && f.length === FEATURE_DIM);
    if (xPos.length === 0) {
        console.warn('[BehaviorModel] No valid feature vectors for training (expected dim', FEATURE_DIM, '). Got dims:', enrollmentFeatures.map(f => f?.length));
        return { xPos: [], xNeg: [], yPos: [], yNeg: [] };
    }

    let realNegatives = [];
    try {
        const stored = await BDB.get('cross_negatives', []);
        if (stored?.length) realNegatives = stored.slice(0, 3);
    } catch { /* fallback to synthetic */ }

    const xNeg = [];
    for (let i = 0; i < xPos.length * 6; i++) {
        if (realNegatives.length > 0 && i % 3 === 0) {
            const base = realNegatives[i % realNegatives.length];
            xNeg.push(base.map(v => v + (Math.random() - 0.5) * 0.3));
        } else {
            xNeg.push(generateNegativeSample(xPos[i % xPos.length]));
        }
    }
    return {
        xPos, xNeg,
        yPos: new Array(xPos.length).fill(1),
        yNeg: new Array(xNeg.length).fill(0)
    };
}

async function fitModel(model, features, epochs) {
    const { xPos, xNeg, yPos, yNeg } = await createTrainingSet(features);
    if (xPos.length === 0) return;
    const xTrain = tf.tensor2d([...xPos, ...xNeg]);
    const yTrain = tf.tensor2d([...yPos, ...yNeg], [yPos.length + yNeg.length, 1]);

    console.log(`🧠 Training behavioral model (${xPos.length} real, ${xNeg.length} negative, ${epochs} epochs)...`);
    await model.fit(xTrain, yTrain, {
        epochs,
        batchSize: 8,
        shuffle: true,
        verbose: 0,
        callbacks: { onEpochEnd: async () => { await tf.nextFrame(); } }
    });

    xTrain.dispose();
    yTrain.dispose();
}

export async function trainBehavioralModel(enrollmentFeatures, epochs = 40) {
    const model = createModel();
    await fitModel(model, enrollmentFeatures, epochs);
    return model;
}

export async function retrainBehavioralModel(model, successfulFeatures, historicalFeatures = [], epochs = 20) {
    if (!model) return null;
    model.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    });
    const corpus = [...historicalFeatures, successfulFeatures].filter(Boolean);
    if (!corpus.length) return model;
    await fitModel(model, corpus, epochs);
    return model;
}

export async function predictBehavior(model, features) {
    if (!model) return 0.5;
    try {
        return tf.tidy(() => {
            const input = tf.tensor2d([features]);
            const pred  = model.predict(input);
            return pred.dataSync()[0];
        });
    } catch {
        return 0.5;
    }
}