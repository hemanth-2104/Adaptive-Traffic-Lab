# CSE 572 Group 18 ensemble update

Keep the **three-step GRU ensemble** as the primary classifier and keep the symbolic checker in **advisory mode**. The five-step ensemble and the one-plus-five blend improved the old pilot score, but both scored below the primary model on the new scenes. The demo includes all three alternatives for comparison.

| Classifier | Validation macro-F1 (105) | Pilot accuracy (102) | Pilot + automatic rules (102) | Targeted diagnostic accuracy (100) | New-scene accuracy (150) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three-step GRU ensemble (primary) | 84.8% | 69.6% | 70.6% | 65.0% | 76.7% |
| One-step GRU ensemble | 83.8% | 69.6% | 69.6% | 64.0% | 77.3% |
| Five-step GRU ensemble | 83.8% | 75.5% | 75.5% | 61.0% | 75.3% |
| One- and five-step blend | 81.9% | 75.5% | 75.5% | 64.0% | 74.0% |
| One- and three-step blend | 83.8% | 70.6% | 71.6% | 64.0% | 78.7% |
| Three- and five-step blend | 81.9% | 74.5% | 74.5% | 64.0% | 75.3% |
| All three GRU depths | 81.9% | 74.5% | 74.5% | 63.0% | 76.7% |
| Feedforward ensemble | 82.9% | 71.6% | 72.5% | 63.0% | 77.3% |
| Regularized linear classifier | 80.0% | 68.6% | 68.6% | 66.0% | 72.0% |

The validation, diagnostic, and new-scene scores in this table preserve the neural prediction. Accuracy columns use different question sets, so compare models within a column.

## What changed

- The earlier **73.5%** result was the mean accuracy of three separate five-step GRU fits with rules. This update averages the three fits' yes/no probabilities first and applies the checker once. The resulting five-step ensemble answered **77 of 102** pilot questions correctly. Automatic rules fixed one answer and broke one, leaving the accuracy at **75.5%**.
- On the previously examined pilot, the five-step ensemble answered six more questions correctly than the current three-step ensemble (77 vs. 71). On the new scenes, it answered two fewer (113 vs. 115). The paired scene-bootstrap 95% interval for the new-scene difference was **−7.3 to +4.7 percentage points**. The one-plus-five blend answered 111 of 150.
- The one-plus-three blend reached **78.7%** on the new scenes, three more correct answers than the primary model. It scored lower on validation and its new-scene interval was **−1.3 to +5.3 points**. Treat this as an exploratory comparison. Choosing it now would use the new holdout to pick a model.

## Rule checks

On the 150-question holdout, the original frame-level fact extractor activated taxonomy rules on **14 questions (9.3%)**. Neither automatic policy changed any candidate's answers, so the new-scene accuracies are identical with and without automatic correction. The five-step ensemble with rules therefore finished at **75.3%**, versus **76.7%** for the advisory primary.

On the existing 100-question targeted diagnostic, the updated three-step ensemble fell from **65% to 51%** with automatic local-detail rules (8 helpful changes, 22 harmful). The five-step ensemble fell from **61% to 49%** (9 helpful, 21 harmful). The earlier **62% to 50%** result used a single one-step checkpoint on the same diagnostic.

An exploratory policy allowed a rule to override an answer only when the maximum class probability was at most 0.70. On that diagnostic, it moved the primary ensemble from 65% to 68% (4 helpful changes, 1 harmful). The cutoff uses raw model probabilities, and the original validation still favored advisory mode. The demo keeps automatic correction as an explicit option and preserves predictions by default.

## Evaluation

- **Models.** Reused the original validation-selected learning rates and the checkpoints for seeds 18, 42 and 572. Each depth averages its three checkpoints' probabilities. Blends give equal weight to each included depth. The linear probe uses the same frozen image-and-question features, train-only normalization and validation-selected regularization.
- **Selection.** Compared candidate models and correction policies using only the original 105 validation questions, then recorded the choice before scoring the candidate test predictions. The original three-step ensemble won with 84.8% macro-F1 in advisory mode.
- **Fresh holdout.** Sampled one eligible frame from each of 50 hash-ordered scenes. Each frame contributes one perception, prediction and planning question. Excluded all pilot and targeted-diagnostic scenes and checked for identical image files across those datasets. Extracted 150 new image-and-question features using the original pinned Qwen revision, pixel budget, and bfloat16 Mac GPU configuration. The new set comes from the same DriveLM release as the pilot.
- **Uncertainty.** Used 10,000 paired bootstrap draws sampled by scene to account for questions that share a scene. The original pilot and diagnostic had already been examined. The new holdout provides a separate check, with enough uncertainty that small differences should be treated cautiously.

## What to say in the final presentation

“After the oral check, we tested ensembles using one, three and five GRU steps. The five-step ensemble reached 75.5% on our original pilot, but on 50 new scenes it scored 75.3% compared with 76.7% for the model we had already chosen. We kept the three-step ensemble and used the rules to flag possible contradictions. On the targeted diagnostic, automatically applying those rules often made the answers worse.”

## Reproduce the comparison

Set up the cached demo as described in the [README](../README.md). Its release bundle includes checkpoints and cached inputs for the original pilot and targeted diagnostic. The app reads the published result summary from `configs/dec_update_summary.json`.

```bash
python scripts/evaluate_dec_update.py
```

To recreate the new holdout, install the research extras, obtain the pinned Qwen weights and the original DriveLM files as described in the README, and prepare the pilot and diagnostic images. Then run:

```bash
python scripts/prepare_demo_images.py --archive data/raw/drivelm_images.zip
python scripts/prepare_dec_holdout.py --facts
python scripts/evaluate_dec_update.py --fresh
```

The scripts save the frozen choices, per-question predictions, scores and intervals under `results/dec_update/`. The test suite checks the three new menu options against 612 saved predictions and rule outcomes.
