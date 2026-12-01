# Demo guide

Follow the [installation instructions](../README.md) and open [localhost:8573](http://127.0.0.1:8573). The demo computes predictions from saved image-question features. The optional source images show the camera views used to produce those features.

## Explore a scene

1. Choose a question or select **Normal ensemble prediction** from the example gallery.
2. Use **Classifier** to compare the feedforward model, GRU classifiers, or ensembles. The probability readouts show changes across model steps.
3. Inspect **Active consistency checks** to see the rules that apply. When the checker flags a contradiction, it shows the proposed alternative. The default advisory mode keeps the classifier's answer.
4. Select **Successful correction** or **Harmful correction** to compare the original answer, the applied correction and the reference. These examples load the original three-step GRU checkpoint with automatic correction enabled for that question. Clear **Allow automatic correction for this example** to restore advisory mode.

Example cases illustrate behavior on individual questions. Use **Experiment results**, **Targeted diagnostic** and **Ensemble comparison** to see aggregate results. See [evaluation notes](EVALUATION.md) for the test sets and [ensemble comparison](DEC_UPDATE_RESULTS.md) for the model selection results.
