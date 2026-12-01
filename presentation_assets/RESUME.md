# Presentation Assets â€” RÃ©sumÃ©

Projet: **Food-101 CNN Comparison**  
DÃ©pÃ´t GitHub: https://github.com/MANARHAMED1/food-101-cnn-comparison  
GÃ©nÃ©rÃ© le: 2026-12-01  

## Tableau rÃ©capitulatif des 6 runs officiels

| Exp | Architecture | StratÃ©gie | Epochs (budget/exÃ©cutÃ©s) | Meilleur epoch | DurÃ©e entraÃ®nement | VRAM pic (MiB) | Temp. max (Â°C) | ParamÃ¨tres | Test Top-1 |
|---|---|---:|:---:|:---:|---:|---:|---:|---:|---:|
| E1 | Custom CNN | From scratch | 50/50 | 46 | 2h 25m 41s | 1054 | 88 | 1 199 173 | 69.44% |
| E2 | MobileNetV2 | From scratch | 50/45 | 37 | 2h 11m 37s | 1812 | 87 | 2 353 253 | 69.55% |
| E3 | MobileNetV2 | Backbone gelÃ© | 30/30 | 27 | 3h 55m 05s | 320 | 82 | 2 353 253 | 58.62% |
| E4_L3 | MobileNetV2 | Fine-tuning L3 | 30/19 | 11 | 0h 55m 31s | 1812 | 87 | 2 353 253 | 70.86% |
| E5 | EfficientNetB0 | Backbone gelÃ© | 30/30 | 30 | 1h 12m 01s | 424 | 83 | 4 136 929 | 63.39% |
| E6_L3 | EfficientNetB0 | Fine-tuning L3 | 30/12 | 4 | 0h 43m 44s | 2042 | 87 | 4 136 929 | 75.19% |

**DurÃ©e totale (6 runs)** : 11h 23m 41s (41021.0 s)  
**DurÃ©e E2â€“E6** : 8h 57m 59s (32279.4 s)  
**DurÃ©e E1** : 2h 25m 41s  

## Nombre de paramÃ¨tres

| ModÃ¨le | ParamÃ¨tres totaux |
|---|---:|
| E1 Custom CNN | 1 199 173 |
| MobileNetV2 (E2/E3/E4_L3) | 2 353 253 |
| EfficientNetB0 (E5/E6_L3) | 4 136 929 |

## Fichiers gÃ©nÃ©rÃ©s

| Fichier | Description |
| `learning_curves\E1_loss.png` | E1 train/val loss, best epoch et réductions LR |
| `learning_curves\E1_top1.png` | E1 train/val Top-1, best epoch et réductions LR |
| `learning_curves\E2_loss.png` | E2 train/val loss, best epoch et réductions LR |
| `learning_curves\E2_top1.png` | E2 train/val Top-1, best epoch et réductions LR |
| `learning_curves\E3_loss.png` | E3 train/val loss, best epoch et réductions LR |
| `learning_curves\E3_top1.png` | E3 train/val Top-1, best epoch et réductions LR |
| `learning_curves\E4_L3_loss.png` | E4_L3 train/val loss, best epoch et réductions LR |
| `learning_curves\E4_L3_top1.png` | E4_L3 train/val Top-1, best epoch et réductions LR |
| `learning_curves\E5_loss.png` | E5 train/val loss, best epoch et réductions LR |
| `learning_curves\E5_top1.png` | E5 train/val Top-1, best epoch et réductions LR |
| `learning_curves\E6_L3_loss.png` | E6_L3 train/val loss, best epoch et réductions LR |
| `learning_curves\E6_L3_top1.png` | E6_L3 train/val Top-1, best epoch et réductions LR |
| `learning_curves\comparison_val_loss.png` | Courbes val_loss comparatives des 6 modèles |
| `learning_curves\comparison_val_top1.png` | Courbes val_top1 comparatives des 6 modèles |
| `test_metrics_bar.png` | Bar chart Top-1/Top-5/Macro-F1 sur le test pour les 6 modÃ¨les |
| `confusion\E6_L3_confusion_matrix.png` | Matrice de confusion 101x101 pour E6_L3 |
| `confusion\E6_L3_top15_classes.csv` | 15 classes les mieux reconnues par E6_L3 (F1 dÃ©croissant) |
| `confusion\E6_L3_bottom15_classes.csv` | 15 classes les moins bien reconnues par E6_L3 (F1 croissant) |
| `confusion/E6_L3_top10_confused_pairs.csv` | 10 paires de classes les plus confondues par E6_L3 |
| `images\dataset_samples_4x3.png` | Grille 4x3 de 12 exemples d'images Food-101 |
| `images\E6_L3_predictions_examples.png` | 6 exemples de prÃ©dictions E6_L3 (3 correctes, 3 incorrectes) |
| `images\augmentation_example.png` | Image originale vs 3 versions augmentÃ©es (transform d'entraÃ®nement) |
| `architecture\E1_architecture.png` | Diagramme architecture E1 avec couches et shapes |
| `architecture/E1_architecture.svg` | Diagramme architecture E1 (SVG) |
| `architecture\MobileNetV2_inverted_residual.png` | SchÃ©ma du bloc inverted residual MobileNetV2 |
| `architecture/MobileNetV2_inverted_residual.svg` | Bloc inverted residual MobileNetV2 (SVG) |
| `architecture\EfficientNetB0_MBConv.png` | SchÃ©ma du bloc MBConv + SE EfficientNetB0 |
| `architecture/EfficientNetB0_MBConv.svg` | Bloc MBConv + SE EfficientNetB0 (SVG) |
| `Food-101_CNN_Comparison_Presentation.pptx` | PrÃ©sentation PowerPoint 26 slides, 16:9, FR, notes orales |
| `RESUME.md` | RÃ©sumÃ© rÃ©capitulatif, durÃ©es, paramÃ¨tres, lien GitHub, liste des fichiers gÃ©nÃ©rÃ©s |

## Ã‰lÃ©ments impossibles / avertissements

1. Dashboard screenshot failed/empty: Project Overview (http://127.0.0.1:54381/overview)
2. Dashboard screenshot failed/empty: Models (http://127.0.0.1:54381/models)
3. Dashboard screenshot failed/empty: Test Evaluation (http://127.0.0.1:54381/test-evaluation)
4. Dashboard screenshot failed/empty: Model Comparison (http://127.0.0.1:54381/comparison)
5. Dashboard screenshot failed/empty: Training dynamics (http://127.0.0.1:54381/training)
6. Dashboard screenshot failed/empty: Performance & resources (http://127.0.0.1:54381/resources)
7. Dashboard screenshot failed/empty: Methodological notes (http://127.0.0.1:54381/notes)
