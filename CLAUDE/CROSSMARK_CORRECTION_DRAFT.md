# Crossmark correction draft (not submitted)

Submission window: 2027-01-11, 9:00 AM to 2027-01-26, 8:00 PM Eastern, on AIAA's Crossmark form.
Update type: Correction (AIAA Crossmark Policy: "in place of what is misleading or wrong, where the publication is otherwise reliable").
Numbers: `paper/NORMAL_SCALING_RESULTS.md`, `paper/NORMAL_SCALING_WINDOWED_RESULTS.md`, `paper/NORMAL_SCALING_REFERENCE_CHECK.md`, `paper/NO_TOPOLOGY_RESULTS.md`, `paper/NO_TOPOLOGY_WINDOWED_RESULTS.md`.

## Correction text (full version)

**Correction: "Label-Free UAV Intrusion Detection via Multi-Manifold Persistent Homology"**

The paper states that the detector is "calibrated exclusively on benign traffic" (Section I) and that "no flow carrying an attack label is used at any stage" (Section III). These statements are incorrect. The means and standard deviations used to standardize the features were computed on the full training split, about 79% of which is attack traffic. No class labels or test flows were used in this step, and the reference cloud, baselines, score normalization, and threshold used normal traffic only.

We repeated the per-flow full-test and time-windowed evaluations with standardization fit to normal training traffic only, recomputing all later steps on the same data splits. Brackets are 95% block-bootstrap intervals.

**Per-flow detection.** The AUC is 0.93 [0.90, 0.96], compared with 0.91 [0.89, 0.93] as published. At the operating threshold, the detection rate is 0.65 (published 0.57) and the false-alarm rate is 0.05 (published 0.06). Detection of Flooding falls from 0.82 to 0.67.

**Per-flow attribution.** The published attributions depend strongly on the standardization, and the following values replace them. One-versus-rest AUCs on the published dominant subspaces fall from 0.79 to 0.56 (Blackhole, Performance), 0.73 to 0.57 (Wormhole, Performance), 0.89 to 0.72 (Sybil, Traffic Volume), and 0.79 to 0.71 (Flooding, Traffic Volume). For Sybil the highest AUC moves to Connection (0.75). For Wormhole, Performance (0.57) and Connection (0.56) are nearly equal.

**Source of the changes.** Refitting the standardization also changed which normal flows were selected as the reference cloud. We separated the two effects on a random subset of 2,352 test flows by keeping the published reference flows. The standardization alone accounts for the lower attribution AUCs on the published dominant subspaces. The lower Flooding detection rate comes instead from the reselected reference flows, so per-class results are also sensitive to the choice of reference cloud, which the paper did not evaluate.

**Windowed variant.** Detection AUCs are 0.87, 0.91, 0.92, and 0.88 for windows of 25, 50, 100, and 200 flows (published 0.87, 0.90, 0.94, and 0.91). The highest AUC falls on the same subspace at every window size for Wormhole (Performance, 0.64 to 0.82), Sybil (Connection, 0.88 to 0.92), and Flooding (Traffic Volume, 0.93 to 0.99), as the dataset's authors predicted. Blackhole is not reliably attributed to any subspace (highest AUC 0.50 to 0.62). This replaces the published per-flow finding that three of the four attributions agree with those predictions and that Sybil is the exception: the agreement now holds at the window level, and Blackhole is the exception. The published statement that the windowed variant gives coarser attribution than the per-flow detector therefore no longer holds.

**Added comparison with label-free baselines.** The Limitations section states that a label-free baseline without topology is needed before the method's cost can be justified. We have now run two, using the corrected standardization and the same subspaces, score normalization, and threshold rule. Per flow, the distance to the nearest reference flow reaches an AUC of 0.97 and an isolation forest reaches 0.96, compared with 0.93 for the topological detector. Averaged over windows, both reach 0.97 to 0.99, compared with 0.88 to 0.92. Both cost far less to compute. On this benchmark, persistent homology therefore does not improve detection over these simpler scores.

**Results not repeated.** The ten-seed results and the Raspberry Pi 5 timings use the original standardization. On the M1 Pro, the mean per-flow time rises from 3.4 to 6.1 s in the probe configuration and from 6.5 to 8.2 s in the full configuration, measured in one session; windowed times are essentially unchanged.

The conclusion that attacks can be detected without labeled attack data is supported by the corrected results, but the detection performance should not be credited to persistent homology. The published conclusion that each attack has a clear dominant subspace at the per-flow level is not.

## Short version (if the form limits length)

**Correction: "Label-Free UAV Intrusion Detection via Multi-Manifold Persistent Homology"**

The paper states that the detector is "calibrated exclusively on benign traffic" and that "no flow carrying an attack label is used at any stage." This is incorrect: the feature means and standard deviations were computed on the full training split, about 79% of which is attack traffic. No class labels or test flows were used in this step. We repeated the per-flow full-test and windowed evaluations with standardization fit to normal training traffic only.

**Detection.** The per-flow AUC is 0.93 (published 0.91) and the detection rate is 0.65 (published 0.57), but Flooding detection falls from 0.82 to 0.67. Windowed AUCs are 0.87 to 0.92 (published 0.87 to 0.94).

**Attribution.** The published per-flow attributions no longer hold. AUCs on the published dominant subspaces fall from 0.73-0.89 to 0.56-0.72. At the window level, Wormhole (Performance), Sybil (Connection), and Flooding (Traffic Volume) each have a consistent dominant subspace, as the dataset's authors predicted. Blackhole does not.

**Added baselines.** We also ran the label-free comparison that the Limitations section calls for. With the corrected standardization, the distance to the nearest reference flow reaches AUCs of 0.97 per flow and 0.97 to 0.99 over windows, at far lower cost. On this benchmark, label-free detection is supported, but persistent homology does not improve it over this simpler score.

The ten-seed results and Raspberry Pi 5 timings were not repeated and use the original standardization.
