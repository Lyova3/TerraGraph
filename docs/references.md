# Reading and attribution

- [EuroSAT, Helber et al.](https://arxiv.org/abs/1709.00029) and [dataset repository](https://github.com/phelber/EuroSAT). The data card documents the exact source, split, license and attribution.
- [Benchmarking Robustness of Foundation Models for Remote Sensing](https://www.youtube.com/watch?v=oyEcDQvZNy4), DataFest Yerevan. See also [Benchmarking Generalization of Foundation Models for Remote Sensing](https://openreview.net/pdf/711face0dc788b669f75a34bb2d5842a8084fab0.pdf). The shared question is how performance changes when inputs shift. This project studies small RGB classifiers, with no foundation-model or cross-band claims.
- [SLIC documentation](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.slic). Achanta et al., “SLIC Superpixels Compared to State-of-the-Art Superpixel Methods,” IEEE TPAMI, 2012.
- [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), Kipf and Welling. The implementation adapts the normalized operator to graph-level readout with residual layers.
- [Graph Attention Networks](https://arxiv.org/abs/1710.10903), Veličković et al. The masked additive attention here uses a single head per layer.
- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929), Dosovitskiy et al. The small encoder here uses mean pooling and a lower-resolution input.
- [Adam](https://arxiv.org/abs/1412.6980), Kingma and Ba, and [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), Loshchilov and Hutter.
- [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261), Hendrycks and Dietterich. The intervention suite and equal-weight mean in this project are custom choices.
