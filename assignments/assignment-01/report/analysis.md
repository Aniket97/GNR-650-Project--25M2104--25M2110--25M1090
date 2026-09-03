# Model analysis (B5)

Checkpoint: `vit_reg96.npz`  (6 layers, 6 heads, D=192, 96px)

## Attention distance / entropy vs depth
`report/figures/analysis_attn_distance_entropy.png`

| layer | mean attn distance | mean entropy |
|---|---|---|
| 1 | 5.656 | 4.243 |
| 2 | 5.784 | 4.184 |
| 3 | 5.827 | 3.972 |
| 4 | 6.014 | 4.239 |
| 5 | 6.240 | 4.599 |
| 6 | 6.341 | 4.713 |

## [CLS] attention maps
`report/figures/analysis_cls_attention.png`

## Positional-embedding structure
`report/figures/analysis_pos_embed.png`

## Per-class validation accuracy
`report/figures/analysis_per_class_acc.png`

```
overall val acc: 0.4624 (macro), 0.4624 (micro)

hardest 8 classes:
  n03838899  acc 0.100  (n=50)
  n03047690  acc 0.120  (n=50)
  n03017168  acc 0.120  (n=50)
  n03075370  acc 0.140  (n=50)
  n02950826  acc 0.180  (n=50)
  n02795169  acc 0.180  (n=50)
  n03773504  acc 0.180  (n=50)
  n02747177  acc 0.200  (n=50)

most-confused pairs (true -> predicted):
  n03535780 -> n03888605  (19x)
  n02114548 -> n02120079  (13x)
  n02443484 -> n02110063  (11x)
  n02111277 -> n02108551  (10x)
  n04596742 -> n03400231  (10x)
  n03888605 -> n03535780  (10x)
  n02871525 -> n04443257  (10x)
  n09256479 -> n02074367  (9x)
```
