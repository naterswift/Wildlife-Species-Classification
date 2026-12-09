**Top-1 accuracy (%)**, mean ± s.d. over seeds

| Method | 1 | 2 | 5 | 10 | 20 | all (≈30) |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2 ViT-B/14, frozen + linear probe | 66.2 ± 1.5 | 74.9 ± 2.6 | 84.2 ± 0.3 | 87.4 ± 0.4 | 89.0 ± 0.2 | 90.0 ± 0.0 |
| CLIP ViT-B/16, frozen + linear probe | 34.2 ± 1.2 | 49.1 ± 2.6 | 65.5 ± 0.4 | 73.3 ± 0.7 | 79.2 ± 0.2 | 81.4 ± 0.0 |
| ResNet-50 (ImageNet), fine-tuned | 18.6 ± 0.6 | 30.4 ± 0.7 | 52.3 ± 0.7 | 67.4 ± 0.6 | 77.0 ± 0.3 | 80.1 ± 0.3 |
| Small CNN, trained from scratch | 2.0 ± 0.4 | 3.0 ± 0.3 | 5.5 ± 0.2 | 12.0 ± 0.8 | 29.0 ± 0.4 | 45.8 ± 0.2 |
| ResNet-50 (ImageNet), frozen + linear probe | 24.5 ± 1.4 | 34.2 ± 2.7 | 49.0 ± 0.9 | 58.5 ± 1.0 | 65.5 ± 0.7 | 68.4 ± 0.1 |

**Macro-F1 (%)**, mean ± s.d. over seeds

| Method | 1 | 2 | 5 | 10 | 20 | all (≈30) |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2 ViT-B/14, frozen + linear probe | 64.4 ± 1.9 | 73.6 ± 3.6 | 83.9 ± 0.2 | 87.3 ± 0.4 | 88.9 ± 0.2 | 90.0 ± 0.1 |
| CLIP ViT-B/16, frozen + linear probe | 31.5 ± 0.7 | 48.0 ± 3.2 | 65.5 ± 0.3 | 73.4 ± 0.6 | 79.3 ± 0.2 | 81.4 ± 0.0 |
| ResNet-50 (ImageNet), fine-tuned | 17.7 ± 0.3 | 29.8 ± 0.7 | 52.2 ± 0.7 | 67.2 ± 0.8 | 77.0 ± 0.3 | 80.2 ± 0.3 |
| Small CNN, trained from scratch | 2.0 ± 0.3 | 2.9 ± 0.3 | 5.3 ± 0.2 | 11.8 ± 0.8 | 29.1 ± 0.4 | 46.0 ± 0.3 |
| ResNet-50 (ImageNet), frozen + linear probe | 22.7 ± 1.0 | 32.7 ± 3.7 | 48.9 ± 0.9 | 58.5 ± 1.2 | 65.5 ± 0.6 | 68.5 ± 0.0 |

**Recall on the worst 10% of species (%)**, mean ± s.d. over seeds

| Method | 1 | 2 | 5 | 10 | 20 | all (≈30) |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2 ViT-B/14, frozen + linear probe | 6.5 ± 2.6 | 15.6 ± 9.8 | 38.1 ± 2.4 | 49.6 ± 2.6 | 54.7 ± 2.1 | 58.2 ± 0.7 |
| CLIP ViT-B/16, frozen + linear probe | 0.3 ± 0.6 | 7.6 ± 3.8 | 25.4 ± 2.8 | 37.4 ± 2.0 | 44.0 ± 1.7 | 47.1 ± 0.0 |
| ResNet-50 (ImageNet), fine-tuned | 0.0 ± 0.0 | 2.5 ± 0.3 | 14.9 ± 0.6 | 26.9 ± 1.7 | 40.2 ± 2.0 | 46.0 ± 0.9 |
| Small CNN, trained from scratch | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 4.4 ± 1.3 | 14.8 ± 0.3 |
| ResNet-50 (ImageNet), frozen + linear probe | 0.0 ± 0.0 | 2.5 ± 1.4 | 13.5 ± 1.3 | 22.1 ± 1.6 | 29.2 ± 0.4 | 32.8 ± 0.9 |
