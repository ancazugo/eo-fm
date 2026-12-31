# Same-year benchmark 2017: scores from cached probabilities

Written by `src/diagnostics/bench2017_score.py`. Populations: common 15,751 test patches, common_seg 13,639.

## common: pooled kappa

|                                         |   AlphaEarth, current mosaic |   AlphaEarth, old copy |   AlphaEarth, old copy, saved models |   Tessera v1.1 |
|:----------------------------------------|-----------------------------:|-----------------------:|-------------------------------------:|---------------:|
| ('classification', 'linear_probe-nano') |                        0.521 |                  0.522 |                                0.552 |          0.554 |
| ('classification', 'mobilenet-nano')    |                        0.538 |                  0.588 |                                0.59  |          0.607 |
| ('classification', 'mobilenet-small')   |                        0.545 |                  0.586 |                                0.556 |          0.64  |

## common_seg: pooled kappa

|                                         |   AlphaEarth, current mosaic |   AlphaEarth, old copy |   AlphaEarth, old copy, saved models |   Tessera v1.1 |
|:----------------------------------------|-----------------------------:|-----------------------:|-------------------------------------:|---------------:|
| ('classification', 'linear_probe-nano') |                        0.518 |                  0.518 |                                0.553 |          0.549 |
| ('classification', 'mobilenet-nano')    |                        0.542 |                  0.594 |                                0.587 |          0.605 |
| ('classification', 'mobilenet-small')   |                        0.547 |                  0.592 |                                0.554 |          0.641 |
| ('segmentation', 'unet-small')          |                        0.428 |                  0.478 |                                0.407 |          0.544 |

## common_segcover: pooled kappa

|                                |   AlphaEarth, current mosaic |   AlphaEarth, old copy |   AlphaEarth, old copy, saved models |   Tessera v1.1 |
|:-------------------------------|-----------------------------:|-----------------------:|-------------------------------------:|---------------:|
| ('segmentation', 'unet-small') |                        0.428 |                  0.478 |                                0.407 |          0.544 |

## own_L: pooled kappa

|                                         |   AlphaEarth, current mosaic |   AlphaEarth, old copy |   AlphaEarth, old copy, saved models |   Tessera v1.1 |
|:----------------------------------------|-----------------------------:|-----------------------:|-------------------------------------:|---------------:|
| ('classification', 'linear_probe-nano') |                        0.521 |                  0.492 |                                0.518 |          0.537 |
| ('classification', 'mobilenet-nano')    |                        0.538 |                  0.559 |                                0.575 |          0.585 |
| ('classification', 'mobilenet-small')   |                        0.545 |                  0.564 |                                0.54  |          0.618 |
| ('segmentation', 'unet-small')          |                        0.428 |                  0.482 |                                0.391 |          0.519 |

## full: pooled kappa

|                                         |   AlphaEarth, current mosaic |   AlphaEarth, old copy |   AlphaEarth, old copy, saved models |   Tessera v1.1 |
|:----------------------------------------|-----------------------------:|-----------------------:|-------------------------------------:|---------------:|
| ('classification', 'linear_probe-nano') |                        0.494 |                  0.474 |                                0.498 |          0.468 |
| ('classification', 'mobilenet-nano')    |                        0.532 |                  0.543 |                                0.577 |          0.472 |
| ('classification', 'mobilenet-small')   |                        0.56  |                  0.574 |                                0.538 |          0.499 |
| ('segmentation', 'unet-small')          |                        0.426 |                  0.472 |                                0.421 |          0.524 |

