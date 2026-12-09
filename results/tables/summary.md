# Headline numbers

## Zero labels

- CLIP zero-shot accuracy: 55.3% with the primary prompt; by prompt: bird 55.3%, photo 55.1%, name 56.1%.

## How few labels are enough

- **DINOv2 probe**: passes CLIP zero-shot (55.3%) at 1 labels per species; matches fine-tuned ResNet-50 on all labels (80.1%) at 5 labels per species; reaches 90% of its own all-label accuracy (90.0%) at 5 labels per species.
- **CLIP probe**: passes CLIP zero-shot (55.3%) at 5 labels per species; matches fine-tuned ResNet-50 on all labels (80.1%) at all (≈30) labels per species; reaches 90% of its own all-label accuracy (81.4%) at 10 labels per species.
- **ResNet-50 fine-tuned**: passes CLIP zero-shot (55.3%) at 10 labels per species; reaches 90% of its own all-label accuracy (80.1%) at 20 labels per species.
- **CNN from scratch**: passes CLIP zero-shot (55.3%) at no tested budget; matches fine-tuned ResNet-50 on all labels (80.1%) at no tested budget; reaches 90% of its own all-label accuracy (45.8%) at all (≈30) labels per species.
- **ResNet-50 probe**: passes CLIP zero-shot (55.3%) at 10 labels per species; matches fine-tuned ResNet-50 on all labels (80.1%) at no tested budget; reaches 90% of its own all-label accuracy (68.4%) at 20 labels per species.

## Confusions (DINOv2 probe, 5 labels per species)

- 74% of errors stay inside the true species' family name group (e.g. sparrow for sparrow); errors spread evenly over all other species would give 4%.

| True species | Predicted as | Share of its test images |
|---|---|---:|
| Whip poor Will | Chuck will Widow | 49% |
| California Gull | Western Gull | 43% |
| Ruby throated Hummingbird | Rufous Hummingbird | 41% |
| Elegant Tern | Caspian Tern | 40% |
| Common Tern | Artic Tern | 37% |
| Long tailed Jaeger | Pomarine Jaeger | 34% |
| Cliff Swallow | Barn Swallow | 34% |
| Slaty backed Gull | Western Gull | 33% |
| Rufous Hummingbird | Ruby throated Hummingbird | 32% |
| Fish Crow | American Crow | 32% |
| Loggerhead Shrike | Great Grey Shrike | 31% |
| Anna Hummingbird | Rufous Hummingbird | 31% |
