# Class report

| model | cache | overall | Seizure | LPD | GPD | LRDA | GRDA | Other | family_Seizure | family_Epileptiform | family_Other | LPD->LRDA | LRDA->LPD | GPD->GRDA | GRDA->GPD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAE d256 mean | twostage_mae_mean_v3-8 | 0.6564 | 0.9248 | 0.9136 | 0.6198 | 0.7879 | 0.6549 | 0.4101 | 0.9248 | 0.7373 | 0.4101 | 0.0973 | 0.1548 | 0.0605 | 0.077 |
| EfficientNet-B0 | twostage_cnn_efficientnet_b0_v3-8 | 0.6438 | 0.8217 | 0.9195 | 0.55 | 0.9681 | 0.5881 | 0.3569 | 0.8217 | 0.7408 | 0.3569 | 0.0805 | 0.112 | 0.058 | 0.0773 |
| MAE-only ensemble | ensemble_mae_weighted | 0.5959 | 0.7658 | 0.8031 | 0.6014 | 0.7444 | 0.5761 | 0.3497 | 0.7658 | 0.6788 | 0.3497 | 0.0976 | 0.1506 | 0.056 | 0.0717 |
| 7-model ensemble | ensemble_7_weighted | 0.5411 | 0.7063 | 0.7196 | 0.499 | 0.7469 | 0.5759 | 0.2994 | 0.7063 | 0.6226 | 0.2994 | 0.0846 | 0.1393 | 0.0531 | 0.0766 |
