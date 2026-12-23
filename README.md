# Matera

[![Matera CI](https://github.com/xoqoniy/gestra/actions/workflows/ci.yml/badge.svg)](https://github.com/xoqoniy/gestra/actions/workflows/ci.yml)

Offline-first preeclampsia and gestational risk triage companion with explainable on-device ML for expectant mothers (weeks 20 to 40).

- **Live Clinical App (GitHub Pages):** https://xoqoniy.github.io/gestra/

## Target audience & real-world problem

Preeclampsia and gestational hypertension can escalate rapidly between monthly OB-GYN appointments, especially for first-time mothers or patients in rural areas. Expectant mothers checking blood pressure at home rarely know whether a creeping +15 mmHg trend over 72 hours requires calling their clinic, and they should never have to upload sensitive pregnancy health records to a third-party cloud LLM.

## How Matera solves it (Explainable, Responsible On-Device AI)

1. **Reproducible On-Device ML (`scripts/train-model.mjs`):** Trains an L2-regularized multinomial logistic regression classifier on 1,200 clinically calibrated maternal health profiles (80/20 stratified split) and exports compact JSON weights (`model-weights.json`) for sub-millisecond offline browser inference.
2. **72-Hour Longitudinal BP Slope Detector (`src/risk-engine.mjs`):** Computes ordinary-least-squares systolic blood pressure trend over the mother's recent check-ins to flag rising hypertension before emergency thresholds.
3. **Deterministic ACOG Clinical Safety Guardrails:** Guarantees High-Risk escalation when BP >= 160/110 mmHg or BP >= 140/90 mmHg with neurological/organ red-flag symptoms (vision changes, severe headache, upper right abdominal pain), preventing dangerous false negatives.
4. **SHAP-Style Per-Feature Attributions & Transparent Model Card:** Every assessment displays the exact top clinical drivers and exposes the full validation confusion matrix, accuracy, and High-Risk recall inside the app.
5. **1-Click Printable OB-GYN Visit Summary PDF:** Generates a structured 1-page clinical handout summarizing 14-day average BP, peak BP, 72h slope, and symptoms for the mother's next appointment.

## Business model

- **Expectant Mothers:** Free (safety is never paywalled)
- **OB-GYN Clinics:** $199/month flat SaaS for structured pre-visit summaries and remote patient monitoring workflows
- **Maternal Health Plans:** $4/member/month to reduce emergency and NICU admissions through early 72-hour trend detection

## How to run & test locally

```sh
npm run train
npm test
```

Zero external runtime dependencies and zero cloud API keys required.
