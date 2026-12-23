# Results from the included pilot

Training seed 13. There are 4,000 training tiles, 1,000 validation tiles and 1,000 test tiles. The same 1,000 test tiles appear in all 22 conditions including clean. Five models produce 110,000 predictions. The 21,000 altered examples per model are repeated views of 1,000 scenes.

## Two different winners

The **no-edge control** had the highest clean accuracy, 80.7%. Its clean macro-F1 was 0.804 and its mean altered accuracy was 50.2%. It uses all nine SLIC features but exchanges no information between different regions.

The **Vision Transformer** had the lowest clean accuracy, 71.7%, and a clean macro-F1 of 0.708. Its mean altered accuracy was the highest at 57.8%. The ranking depends on the intervention. At the strongest noise level, ViT classified 70.5% correctly while the CNN reached 25.0%. Under the strongest occlusion, the CNN reached 57.1% and the ViT 40.8%. The ViT input includes a 2×2 averaging step. Test a matched alternative before attributing this to attention.

The **CNN** scored 75.8% clean, 0.747 clean macro-F1 and 51.7% mean altered accuracy. **GCN** scored 79.3%, 0.788 and 48.5%. **GAT** scored 80.3%, 0.799 and 48.1%. These figures are rounded. The full-precision values are in [scores.csv](../results/pilot/scores.csv) and [summary.json](../results/pilot/summary.json).

## Did neighborhood messages add value?

Pairing the clean predictions shows that the GCN and its control were both correct on 759 tiles and both wrong on 159. GCN alone was correct on 34, the control alone on 48. Their difference was −1.40 percentage points, with a 95% paired tile bootstrap interval of −3.20 to +0.40 points. These observations do not resolve a clear clean advantage. Across all altered conditions, the difference was −1.63 points, with an interval of −2.24 to −1.02.

**Exploratory sensitivity analysis.** After seeing the results, we isolated each family and also recomputed the difference without that family. For the three gray occlusions alone, the difference was −13.03 points (interval −15.00 to −11.00). For the other 18 conditions combined it was +0.27 points (interval −0.27 to +0.83). The direction also varies across families, with JPEG alone favoring the GCN by 4.40 points. A claim that messages generally hurt would go beyond this evidence.

The intervals resample held-out tiles, conditional on these fits. They do not include training randomness or spatial clustering, and there is no multiple-comparison correction. The possible sensitivity to occlusion merits a fresh test with varied mask colors, sizes and positions and several training seeds.

## Reproduce a case

Select **Occlusion → Strong → Pasture → Pasture_978.jpg** in the [report](../results/pilot/index.html). All five models originally predicted Pasture. With 25% of pixels masked, the GCN and GAT predict Annual Crop, ViT predicts River, while the control and CNN retain Pasture. This case was picked to illustrate disagreement. Its softmax scores should not be treated as calibrated confidence.

To check the primary contrast and sensitivity analysis, run from the project root:

```bash
python -m terragraph.inspect_results gcn no_edges
python -m terragraph.inspect_results gcn no_edges --condition occlusion-3
python -m terragraph.sensitivity
```

## What to try next

First check reproducibility across seeds using the repeat configuration. Then compare two matched GCN runs in a diagnostic experiment, one recomputing regions on changed pixels and another retaining the original segmentation while updating features. The latter requires a clean reference and is an analysis tool only. A separate geographic split would address a different question about transfer to new locations.
