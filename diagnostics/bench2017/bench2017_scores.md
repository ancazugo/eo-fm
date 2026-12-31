# Same-year benchmark 2017: scores from cached probabilities

Written by `src/diagnostics/bench2017_score.py`. Populations: common 18,140 test patches, common_seg 15,679.

## common: pooled kappa

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v2 |   Tessera v2, 2nd run |   Tessera v2, trained on L |
|:----------------------------------------|-------------:|---------------:|---------------:|-------------:|----------------------:|---------------------------:|
| ('classification', 'linear_probe-nano') |        0.518 |          0.382 |          0.537 |        0.518 |                nan    |                    nan     |
| ('classification', 'mobilenet-nano')    |        0.576 |          0.55  |          0.585 |        0.615 |                nan    |                    nan     |
| ('classification', 'mobilenet-small')   |        0.54  |          0.571 |          0.618 |        0.626 |                nan    |                      0.622 |
| ('classification', 'resnet-nano')       |        0.52  |          0.542 |          0.561 |        0.556 |                nan    |                    nan     |
| ('classification', 'resnet-small')      |        0.495 |          0.552 |          0.559 |        0.57  |                  0.56 |                    nan     |
| ('classification', 'shallow_cnn-nano')  |        0.538 |          0.515 |          0.539 |        0.573 |                nan    |                    nan     |
| ('classification', 'shallow_cnn-small') |        0.513 |          0.551 |          0.574 |        0.582 |                nan    |                    nan     |

## common_seg: pooled kappa

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps masked |   Tessera v2 |   Tessera v2, 2nd run |   Tessera v2, trained on L |
|:----------------------------------------|-------------:|---------------:|---------------:|----------------------------:|-------------:|----------------------:|---------------------------:|
| ('classification', 'linear_probe-nano') |        0.52  |          0.385 |          0.534 |                     nan     |        0.518 |               nan     |                    nan     |
| ('classification', 'mobilenet-nano')    |        0.574 |          0.551 |          0.584 |                     nan     |        0.619 |               nan     |                    nan     |
| ('classification', 'mobilenet-small')   |        0.54  |          0.573 |          0.619 |                     nan     |        0.63  |               nan     |                      0.626 |
| ('classification', 'resnet-nano')       |        0.518 |          0.542 |          0.559 |                     nan     |        0.56  |               nan     |                    nan     |
| ('classification', 'resnet-small')      |        0.496 |          0.557 |          0.561 |                     nan     |        0.575 |                 0.566 |                    nan     |
| ('classification', 'shallow_cnn-nano')  |        0.538 |          0.522 |          0.543 |                     nan     |        0.574 |               nan     |                    nan     |
| ('classification', 'shallow_cnn-small') |        0.517 |          0.556 |          0.571 |                     nan     |        0.585 |               nan     |                    nan     |
| ('segmentation', 'fcn8-nano')           |        0.428 |        nan     |          0.537 |                       0.48  |        0.473 |               nan     |                    nan     |
| ('segmentation', 'fcn8-small')          |        0.467 |        nan     |          0.52  |                       0.544 |        0.539 |               nan     |                    nan     |
| ('segmentation', 'unet-nano')           |        0.473 |        nan     |          0.536 |                       0.497 |        0.47  |               nan     |                    nan     |
| ('segmentation', 'unet-small')          |        0.391 |        nan     |          0.549 |                       0.519 |        0.562 |               nan     |                    nan     |

## common_segcover: pooled kappa

|                                |   AlphaEarth |   Tessera v1.1 |   Tessera v1.1, gaps masked |   Tessera v2 |
|:-------------------------------|-------------:|---------------:|----------------------------:|-------------:|
| ('segmentation', 'fcn8-nano')  |        0.428 |          0.537 |                       0.48  |        0.474 |
| ('segmentation', 'fcn8-small') |        0.467 |          0.52  |                       0.544 |        0.539 |
| ('segmentation', 'unet-nano')  |        0.473 |          0.536 |                       0.496 |        0.47  |
| ('segmentation', 'unet-small') |        0.391 |          0.549 |                       0.519 |        0.562 |

## own_L: pooled kappa

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps masked |   Tessera v2 |   Tessera v2, 2nd run |   Tessera v2, trained on L |
|:----------------------------------------|-------------:|---------------:|---------------:|----------------------------:|-------------:|----------------------:|---------------------------:|
| ('classification', 'linear_probe-nano') |        0.518 |          0.382 |          0.537 |                     nan     |        0.518 |                nan    |                    nan     |
| ('classification', 'mobilenet-nano')    |        0.575 |          0.55  |          0.585 |                     nan     |        0.615 |                nan    |                    nan     |
| ('classification', 'mobilenet-small')   |        0.54  |          0.571 |          0.618 |                     nan     |        0.626 |                nan    |                      0.622 |
| ('classification', 'resnet-nano')       |        0.52  |          0.542 |          0.561 |                     nan     |        0.556 |                nan    |                    nan     |
| ('classification', 'resnet-small')      |        0.495 |          0.552 |          0.559 |                     nan     |        0.57  |                  0.56 |                    nan     |
| ('classification', 'shallow_cnn-nano')  |        0.538 |          0.515 |          0.539 |                     nan     |        0.573 |                nan    |                    nan     |
| ('classification', 'shallow_cnn-small') |        0.513 |          0.551 |          0.574 |                     nan     |        0.582 |                nan    |                    nan     |
| ('segmentation', 'fcn8-nano')           |        0.428 |        nan     |          0.537 |                       0.48  |        0.474 |                nan    |                    nan     |
| ('segmentation', 'fcn8-small')          |        0.467 |        nan     |          0.52  |                       0.544 |        0.539 |                nan    |                    nan     |
| ('segmentation', 'unet-nano')           |        0.473 |        nan     |          0.536 |                       0.496 |        0.47  |                nan    |                    nan     |
| ('segmentation', 'unet-small')          |        0.391 |        nan     |          0.549 |                       0.519 |        0.562 |                nan    |                    nan     |

## full: pooled kappa

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps masked |   Tessera v2 |   Tessera v2, 2nd run |   Tessera v2, trained on L |
|:----------------------------------------|-------------:|---------------:|---------------:|----------------------------:|-------------:|----------------------:|---------------------------:|
| ('classification', 'linear_probe-nano') |        0.498 |          0.396 |          0.468 |                     nan     |        0.542 |               nan     |                     nan    |
| ('classification', 'mobilenet-nano')    |        0.577 |          0.575 |          0.472 |                     nan     |        0.64  |               nan     |                     nan    |
| ('classification', 'mobilenet-small')   |        0.538 |          0.592 |          0.499 |                     nan     |        0.661 |               nan     |                       0.63 |
| ('classification', 'resnet-nano')       |        0.529 |          0.568 |          0.478 |                     nan     |        0.6   |               nan     |                     nan    |
| ('classification', 'resnet-small')      |        0.498 |          0.578 |          0.446 |                     nan     |        0.613 |                 0.591 |                     nan    |
| ('classification', 'shallow_cnn-nano')  |        0.523 |          0.522 |          0.444 |                     nan     |        0.612 |               nan     |                     nan    |
| ('classification', 'shallow_cnn-small') |        0.513 |          0.568 |          0.471 |                     nan     |        0.616 |               nan     |                     nan    |
| ('segmentation', 'fcn8-nano')           |        0.412 |        nan     |          0.461 |                       0.475 |        0.506 |               nan     |                     nan    |
| ('segmentation', 'fcn8-small')          |        0.483 |        nan     |          0.453 |                       0.547 |        0.559 |               nan     |                     nan    |
| ('segmentation', 'unet-nano')           |        0.471 |        nan     |          0.473 |                       0.496 |        0.494 |               nan     |                     nan    |
| ('segmentation', 'unet-small')          |        0.421 |        nan     |          0.496 |                       0.524 |        0.584 |               nan     |                     nan    |

