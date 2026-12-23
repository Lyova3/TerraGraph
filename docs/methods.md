# Experimental protocol

## Questions

1. Which compact classifier has the highest accuracy on the clean test set and across the preselected corruptions?
2. Does including edges between adjacent regions improve on the same network with only self-loops?
3. Which changes cause a particular model to lose accuracy, and which classes are most often confused?

The second question has a controlled intervention. The first compares whole systems that differ in feature engineering, parameter count, pooling and inductive bias. It cannot isolate an architectural cause.

## Fixed choices

See [the data card](../data/README.md) for splitting and attribution. All variants start from scratch on clean RGB images. Pixel-wise and region-wise channel means and population standard deviations are fitted separately on training data only. Every valid region counts once in the region statistics. Standard deviations are floored at 0.000001. No geometric augmentation, pretrained encoder or test-time tuning is used.

Each model trains with the same permutation generator and cross-entropy on logits. The optimizer is AdamW with learning rate 0.002, default beta values 0.9 and 0.999, weight decay 0.01 on all parameters, and gradient norm clipping at 1. The learning rate follows a cosine schedule with a step after each epoch. The pilot uses training seed 13, 12 epochs, batch size 128 and one PyTorch CPU thread. The earliest epoch with maximum clean validation accuracy wins. The test sweep uses these frozen checkpoints in evaluation mode. Additional configurations are separate experiments.

### Pixels and tokens

- **CNN.** Three convolution, batch normalization and GELU blocks. A 4 by 4 kernel with stride 4 makes 16 channels. Two 3 by 3 convolutions with stride 2 and padding 1 make 32 and 48 channels. Mean spatial pooling and a linear head produce ten logits.
- **ViT.** Average pooling first reduces 64 by 64 to 32 by 32. A stride-8 convolution with 8 by 8 kernels creates 16 nonoverlapping tokens, each 32 dimensional. Add learned positions, then two pre-norm Transformer encoder layers with four heads, feed-forward dimension 64, GELU and 0.1 dropout. Mean pool, normalize, and classify. No class token. The early pooling is an information bottleneck that can affect robustness.

### Regions and messages

SLIC uses a target of 36 regions, compactness 12, sigma 0.5, six iterations maximum, Lab conversion and enforced connectivity. The number of regions can vary. Shared horizontal or vertical pixel boundaries create edges. Corner contact alone does not. Self-loops are included. Each region has nine features in the order mean RGB, population standard deviation RGB, centroid x and y scaled to [0,1], and fraction of image area. The RGB statistics start from RGB / 255. A node's centroid is the average column and row divided by 63.

Batches use zero-padded dense boolean adjacency. Validity comes from the diagonal. Nonlinearities and linear biases can make padding nonzero, so the network masks both intermediate states and final pooling. Dense matrices keep message passing readable at this size, with a quadratic cost in the padded node count.

All region networks embed features at width 64 using a linear layer and GELU. Each of three blocks has a bias-free linear projection, message aggregation, LayerNorm, GELU, and residual addition. Mean pooling over valid nodes precedes LayerNorm and the classifier. No area weighting is used at pooling.

- **GCN.** With self-loops already included, weights are D^(-1/2) A D^(-1/2). D contains row sums. One block aggregates a neighborhood, three blocks allow paths up to three edges long.
- **GAT.** Each block learns two scalar projections of the projected node value. For a pair, add the sender and receiver terms, apply LeakyReLU with negative slope 0.2, mask non-edges and softmax over allowed neighbors. A final mask zeros padded rows. Single-head attention is local to the graph.
- **No edges.** Replace A with identity on valid nodes. This controls for the SLIC features, parameter count, model initialization, residual path, minibatch order and optimizer. It still sees region positions and areas. The comparison estimates the incremental effect of the particular adjacency rule, not all spatial reasoning.

## Perturbations

All transformations start from the original test tile and preserve the 64 by 64 shape. Rebuild the graph after each transformation. No clean segmentation is reused. Random interventions reuse the same draw across severity levels. Their seed is the first eight bytes of SHA-256 of `tg/{kind}/{archive member name}` read as a big-endian integer. All models receive identical test inputs.

- Resolution reduces side length to 32, 16 or 8 using box filtering, then restores 64 by bilinear interpolation.
- Noise adds independent normal values with standard deviations 4, 10 or 20 on the 0 to 255 scale.
- Blur applies Pillow Gaussian blur with radius 0.7, 1.4 or 2.1.
- Occlusion masks one square of side 16, 24 or 32 at a seeded center with RGB 128. This covers 6.25%, 14.06% or 25% of pixels.
- Haze mixes 5%, 12% or 24% white into the image. This is a contrast and brightness intervention, not a physical cloud model.
- Darkness multiplies RGB by 0.90, 0.75 or 0.60.
- JPEG re-encodes the decoded image at quality 40, 20 or 8. Library versions can affect the exact pixels.

## Metrics and uncertainty

Accuracy is the fraction of correct labels. For each class F1 is 2TP / (2TP + FP + FN), with zero when the denominator is zero. Macro-F1 averages over all ten classes. Each model's corrupted accuracy is the equal-weight mean across the 21 altered conditions, excluding clean. The drop is 100 times clean accuracy minus 100 times corrupted accuracy in percentage points. A model can have a small drop by starting low. Inspect both levels.

For a contrast A minus B, compute a correctness difference per tile, averaged over model seeds and selected conditions within tile. Draw 2,000 samples of tile indices with replacement using RNG seed 421. Percentiles 2.5 and 97.5 of the means give an approximate paired interval. The clean contrast is computed separately. A tile and its 21 versions stay together. This conditions on fitted networks and a fixed intervention suite, assumes independent tiles, ignores spatial clustering and does not correct for multiple contrasts. The analysis is exploratory. Do not interpret an interval crossing zero as evidence of equivalence.

## Artifacts and checks

`predictions.npz` contains float32 probabilities with axes model, seed, condition, test image and class. Other arrays name those axes and give labels. Use NumPy with its default pickle-disabled loading. The CSV files store metrics as fractions except for fields ending in _pp. Checkpoint CSV files log epoch learning rate, training loss, validation accuracy and wall seconds including validation. Wall seconds reflect machine load and are unsuitable for architecture speed rankings. The report pools counts over seeds for recall and averages probabilities over seeds only for the example panel.

The primary test set has now been inspected. Treat further choices motivated by these results as exploratory. For a new confirmatory experiment, fix the protocol ahead of time and reserve a fresh evaluation set, preferably grouped by geography.
