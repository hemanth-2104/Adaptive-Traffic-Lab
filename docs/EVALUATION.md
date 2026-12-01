# Evaluation and reproducibility

The targeted diagnostic contains 100 questions selected by wording from 96 scenes outside the 210-scene pilot. It is a targeted diagnostic, not a representative benchmark. Labels remained separate during inference. All model weights are unchanged.

Original validation macro-F1 selected the one-step GRU, not the five-step model with the highest old test score. Verification results below use seed 18 consistently.

| Condition | Accuracy | Questions with active rules | Beneficial corrections | Harmful corrections |
|---|---:|---:|---:|---:|
| Selected neural head | 62% | — | — | — |
| Constrained facts from full context | 52% | 49 | 9 | 19 |
| Constrained facts with local detail | 50% | 50 | 9 | 21 |

For local-detail verification, the accuracy change relative to the neural head is −12 percentage points; the paired scene-bootstrap 95% interval is approximately [−21.4, −1.0] points. The full-context change is −10 points, with interval [−19.8, 0.0]. These intervals describe this selected diagnostic and one seed.

Across three seeds, neural accuracy means are 64.7% feedforward, 63.0% parameter-matched feedforward, 63.7% one-step GRU, 62.7% three-step GRU, and 64.3% five-step GRU. The original validation-selected question-only classifier reaches 52%, and the training-majority control reaches 55%. These scores do not establish a recurrent-model advantage.

The initial free-form JSON implementation failed its label-free schema smoke test and was stopped before accuracy scoring. Its outputs are retained. The replacement uses constrained next-token category choices, so all 100 outputs have valid schemas by construction. That is a software property, not evidence that the visual facts are correct. Restricted category scores are not calibrated confidence.

The controlled extraction comparison uses the same categorical prompts and total fact-pass pixel budget. Adding local detail redistributes the visual pixels. It does not improve accuracy here. The targeted comparison uses cached diagnostic predictions. The main demo uses pilot examples to illustrate rule outcomes.

The adaptive option is separate and exploratory. On the previously inspected pilot holdout, its validation-selected threshold uses 2.25 of five possible recurrent steps on average and reaches 69.6% accuracy. Its actual early-exit implementation is exposed in the demo, but no end-to-end latency gain or faithful reasoning claim follows.

The diagnostic outputs are in `results/final_demo/`. The independent fact audit remains incomplete, so the results do not establish which individual errors came from fact extraction or rule design. See the [ensemble comparison](DEC_UPDATE_RESULTS.md) for the separate 50-scene evaluation.

## Reproduce the research pipeline

The [cached demo](../README.md) runs on CPU. Full reproduction also requires the original DriveLM data and the pinned pretrained Qwen model. Work in a separate checkout to keep downloaded replay assets intact.

```bash
python -m pip install -e ".[research,test]"
python scripts/download_data.py
python scripts/download_model.py
traffic-lab prepare
traffic-lab extract-images
traffic-lab infer
traffic-lab train
python -m nslcot.cot_finalization
traffic-lab evaluate
python -m nslcot.evidence_probe
traffic-lab analyze
python scripts/evaluate_ensemble.py
python scripts/adaptive_refinement.py
python scripts/run_constrained_diagnostic.py
python scripts/summarize_final_demo.py
```

The recorded feature extraction used bfloat16 on Apple Metal. Fresh inference on other platforms may differ numerically. See [installation verification](VERIFICATION.md) for replay checks that use the recorded features and checkpoints.
