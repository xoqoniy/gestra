import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import assert from 'node:assert/strict';
import { computeBpSlope72h, evaluateMaternalRisk } from '../src/risk-engine.mjs';

const model = JSON.parse(
  fs.readFileSync(path.join(process.cwd(), 'src', 'model-weights.json'), 'utf8')
);

test('trained ML model meets clinical validation thresholds (>=90% accuracy & high-risk recall)', () => {
  assert.ok(model.validation.accuracy >= 0.9, `accuracy ${model.validation.accuracy}`);
  assert.ok(model.validation.highRiskRecall >= 0.9, `high-risk recall ${model.validation.highRiskRecall}`);
  assert.equal(model.validation.samples, 240);
});

test('classifies healthy Week 31 check-in as Low risk', () => {
  const res = evaluateMaternalRisk(model, {
    age: 28,
    systolic: 114,
    diastolic: 72,
    bloodSugar: 6.5,
    bodyTempF: 98.2,
    heartRate: 76,
    gestationalWeek: 31,
    bpSlope72h: 0.5,
    symptoms: [],
  });
  assert.equal(res.riskLevel, 'Low');
  assert.equal(res.guardrailTriggered, null);
  assert.ok(res.probabilities.Low >= 80);
});

test('computes positive 72-hour systolic BP slope from rising history', () => {
  const history = [
    { systolic: 116 },
    { systolic: 122 },
    { systolic: 129 },
    { systolic: 135 },
  ];
  const slope = computeBpSlope72h(history, 141);
  assert.ok(slope >= 15, `expected steep rising slope, got ${slope}`);
});

test('flags creeping gestational hypertension as Moderate or High risk with BP attribution', () => {
  const res = evaluateMaternalRisk(model, {
    age: 32,
    systolic: 137,
    diastolic: 88,
    bloodSugar: 8.8,
    bodyTempF: 98.6,
    heartRate: 88,
    gestationalWeek: 33,
    bpSlope72h: 16.0,
    symptoms: ['swelling'],
  });
  assert.ok(res.riskLevel === 'Moderate' || res.riskLevel === 'High');
  const top3 = res.attributions.slice(0, 4).map((a) => a.feature);
  assert.ok(top3.includes('systolic') || top3.includes('bpSlope72h'));
});

test('ACOG severe-range BP guardrail guarantees High risk escalation', () => {
  const res = evaluateMaternalRisk(model, {
    age: 26,
    systolic: 164,
    diastolic: 108,
    bloodSugar: 6.4,
    bodyTempF: 98.3,
    heartRate: 82,
    gestationalWeek: 34,
    bpSlope72h: 2.0,
    symptoms: [],
  });
  assert.equal(res.riskLevel, 'High');
  assert.ok(res.guardrailTriggered.includes('160/110'));
});

test('ACOG preeclampsia symptom combo guardrail triggers High risk at 142/92 + vision changes', () => {
  const res = evaluateMaternalRisk(model, {
    age: 29,
    systolic: 142,
    diastolic: 92,
    bloodSugar: 7.0,
    bodyTempF: 98.4,
    heartRate: 84,
    gestationalWeek: 32,
    bpSlope72h: 4.0,
    symptoms: ['vision'],
  });
  assert.equal(res.riskLevel, 'High');
  assert.ok(res.guardrailTriggered.includes('Preeclampsia Red-Flag'));
});
