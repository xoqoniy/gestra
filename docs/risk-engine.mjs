export const FEATURE_LABELS = {
  age: 'Maternal age',
  systolic: 'Systolic blood pressure',
  diastolic: 'Diastolic blood pressure',
  bloodSugar: 'Blood glucose (mmol/L)',
  bodyTempF: 'Body temperature (F)',
  heartRate: 'Resting heart rate',
  gestationalWeek: 'Gestational week',
  bpSlope72h: '72-hour systolic BP trend',
  symptomScore: 'Preeclampsia symptom count',
};

export const SYMPTOM_FLAGS = [
  { id: 'headache', label: 'Severe persistent headache', weight: 1 },
  { id: 'vision', label: 'Blurred vision or light flashes', weight: 2 },
  { id: 'swelling', label: 'Sudden face or hand swelling (edema)', weight: 1 },
  { id: 'ruqPain', label: 'Upper right abdominal pain', weight: 2 },
  { id: 'shortBreath', label: 'Shortness of breath at rest', weight: 1 },
];

function softmax(logits) {
  const m = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

/**
 * Computes 72-hour systolic blood pressure slope (mmHg change over last 3 days)
 * using ordinary least squares on timestamped check-ins.
 */
export function computeBpSlope72h(history, currentSystolic) {
  const recent = (history || []).slice(-4);
  if (recent.length < 2) return 0;
  const ys = [...recent.map((h) => Number(h.systolic)), Number(currentSystolic)];
  const n = ys.length;
  const xs = ys.map((_, i) => i);
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - meanX) * (ys[i] - meanY);
    den += (xs[i] - meanX) ** 2;
  }
  const slopePerStep = den ? num / den : 0;
  return Number((slopePerStep * 3).toFixed(1));
}

/**
 * Evaluates a maternal check-in using the trained calibrated ML model,
 * computes per-feature SHAP-style log-odds attributions, and enforces
 * ACOG clinical red-flag escalation guardrails.
 */
export function evaluateMaternalRisk(model, input) {
  const symptoms = input.symptoms || [];
  const symptomScore = SYMPTOM_FLAGS.reduce(
    (acc, s) => acc + (symptoms.includes(s.id) ? s.weight : 0),
    0
  );

  const vector = {
    age: Number(input.age ?? 29),
    systolic: Number(input.systolic ?? 118),
    diastolic: Number(input.diastolic ?? 76),
    bloodSugar: Number(input.bloodSugar ?? 6.8),
    bodyTempF: Number(input.bodyTempF ?? 98.4),
    heartRate: Number(input.heartRate ?? 78),
    gestationalWeek: Number(input.gestationalWeek ?? 31),
    bpSlope72h: Number(input.bpSlope72h ?? 0),
    symptomScore,
  };

  const z = model.features.map((f, j) => (vector[f] - model.means[j]) / model.stds[j]);
  const logits = model.weights.map((w, c) =>
    w.reduce((acc, wj, j) => acc + wj * z[j], model.biases[c])
  );
  const probs = softmax(logits);
  let mlClassIdx = probs.indexOf(Math.max(...probs));

  // ACOG clinical red-flag safety guardrails (Responsible AI: deterministic override for emergencies)
  const severeBp = vector.systolic >= 160 || vector.diastolic >= 110;
  const preeclampsiaCombo =
    (vector.systolic >= 140 || vector.diastolic >= 90) &&
    (symptoms.includes('vision') || symptoms.includes('ruqPain') || symptoms.includes('headache'));
  const multiSymptomAlert = symptomScore >= 3;
  const steepCreep = vector.bpSlope72h >= 15 && vector.systolic >= 134;

  let guardrailTriggered = null;
  let finalClassIdx = mlClassIdx;

  if (severeBp) {
    finalClassIdx = 2;
    guardrailTriggered = 'ACOG Severe-Range BP Guardrail (>=160/110 mmHg)';
  } else if (preeclampsiaCombo) {
    finalClassIdx = 2;
    guardrailTriggered = 'ACOG Preeclampsia Red-Flag Guardrail (BP >=140/90 + neurological/organ symptom)';
  } else if (multiSymptomAlert && finalClassIdx < 1) {
    finalClassIdx = 1;
    guardrailTriggered = 'Multi-Symptom Clinical Guardrail (multiple preeclampsia symptoms logged)';
  } else if (steepCreep && finalClassIdx < 1) {
    finalClassIdx = 1;
    guardrailTriggered = '72-Hour Rising BP Trend Guardrail (+15 mmHg creep)';
  }

  // Per-feature contribution toward the High vs Low risk log-odds (SHAP-style linear attribution)
  const rawContribs = model.features.map((f, j) => {
    const deltaW = model.weights[2][j] - model.weights[0][j];
    const impact = deltaW * z[j];
    return {
      feature: f,
      label: FEATURE_LABELS[f] || f,
      value: vector[f],
      impact: Number(impact.toFixed(3)),
    };
  });

  const absTotal = rawContribs.reduce((a, c) => a + Math.abs(c.impact), 0) || 1;
  const attributions = rawContribs
    .map((c) => ({
      ...c,
      sharePct: Math.round((Math.abs(c.impact) / absTotal) * 100),
      direction: c.impact >= 0 ? 'increases' : 'lowers',
    }))
    .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

  const riskLevel = model.classes[finalClassIdx];
  const guidance =
    riskLevel === 'High'
      ? {
          headline: 'Contact your OB-GYN or maternity triage today',
          detail:
            'Your blood pressure or symptom pattern matches clinical preeclampsia warning criteria. Rest on your left side, re-check BP in 15 minutes, and call your obstetric care team.',
        }
      : riskLevel === 'Moderate'
        ? {
            headline: 'Repeat BP check in 4 hours and message your clinic',
            detail:
              'Vitals show an elevated or rising trend compared to baseline. Avoid strenuous activity, hydrate, log an evening reading, and share your 14-day PDF summary with your midwife or OB-GYN.',
          }
        : {
            headline: 'Vitals within normal gestational range',
            detail:
              'Blood pressure, glucose, and symptom checks look steady. Keep logging once daily to maintain your longitudinal baseline.',
          };

  return {
    riskLevel,
    mlPredictedLevel: model.classes[mlClassIdx],
    guardrailTriggered,
    probabilities: {
      Low: Math.round(probs[0] * 100),
      Moderate: Math.round(probs[1] * 100),
      High: Math.round(probs[2] * 100),
    },
    vector,
    attributions,
    guidance,
    disclaimer:
      'Gestra is an educational risk-triage and visit-prep companion, not a medical diagnosis. Always follow your obstetrician or emergency care team.',
  };
}
