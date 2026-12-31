# Same-year benchmark 2017: scores from cached probabilities

Written by `src/diagnostics/bench2017_score.py`. Populations: common 15,750 test patches, common_seg 13,628.

## common: pooled kappa, mean over seeds

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|-------------:|
| ('classification', 'linear_probe-nano') |        0.527 |          0.391 |          0.551 |        0.552 |
| ('classification', 'mobilenet-nano')    |        0.551 |          0.595 |          0.601 |        0.635 |
| ('classification', 'mobilenet-small')   |        0.543 |          0.602 |          0.641 |        0.629 |
| ('classification', 'resnet-nano')       |        0.551 |          0.576 |          0.583 |        0.592 |
| ('classification', 'resnet-small')      |        0.534 |          0.577 |          0.577 |        0.582 |
| ('classification', 'shallow_cnn-nano')  |        0.502 |          0.536 |          0.549 |        0.56  |
| ('classification', 'shallow_cnn-small') |        0.524 |          0.571 |          0.598 |        0.554 |

## common: seeds per cell

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|-------------:|
| ('classification', 'linear_probe-nano') |            3 |              3 |              3 |            3 |
| ('classification', 'mobilenet-nano')    |            3 |              3 |              3 |            3 |
| ('classification', 'mobilenet-small')   |            3 |              3 |              3 |            3 |
| ('classification', 'resnet-nano')       |            1 |              1 |              1 |            1 |
| ('classification', 'resnet-small')      |            1 |              1 |              1 |            1 |
| ('classification', 'shallow_cnn-nano')  |            1 |              1 |              1 |            1 |
| ('classification', 'shallow_cnn-small') |            1 |              1 |              1 |            1 |

## common_seg: pooled kappa, mean over seeds

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |        0.525 |          0.395 |          0.546 |                       nan     |        0.551 |
| ('classification', 'mobilenet-nano')    |        0.55  |          0.597 |          0.6   |                       nan     |        0.639 |
| ('classification', 'mobilenet-small')   |        0.543 |          0.605 |          0.639 |                       nan     |        0.63  |
| ('classification', 'resnet-nano')       |        0.555 |          0.575 |          0.58  |                       nan     |        0.592 |
| ('classification', 'resnet-small')      |        0.537 |          0.583 |          0.579 |                       nan     |        0.58  |
| ('classification', 'shallow_cnn-nano')  |        0.507 |          0.543 |          0.552 |                       nan     |        0.562 |
| ('classification', 'shallow_cnn-small') |        0.528 |          0.575 |          0.594 |                       nan     |        0.557 |
| ('segmentation', 'fcn8-nano')           |        0.441 |        nan     |          0.498 |                         0.552 |        0.507 |
| ('segmentation', 'fcn8-small')          |        0.467 |        nan     |          0.564 |                         0.546 |        0.579 |
| ('segmentation', 'unet-nano')           |        0.465 |        nan     |          0.517 |                         0.547 |        0.569 |
| ('segmentation', 'unet-small')          |        0.479 |        nan     |          0.565 |                         0.577 |        0.592 |

## common_seg: seeds per cell

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-nano')    |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-small')   |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'resnet-nano')       |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'resnet-small')      |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-nano')  |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-small') |            1 |              1 |              1 |                           nan |            1 |
| ('segmentation', 'fcn8-nano')           |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'fcn8-small')          |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-nano')           |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-small')          |            3 |            nan |              3 |                             1 |            3 |

## common_segcover: pooled kappa, mean over seeds

|                                |   AlphaEarth |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:-------------------------------|-------------:|---------------:|------------------------------:|-------------:|
| ('segmentation', 'fcn8-nano')  |        0.441 |          0.498 |                         0.552 |        0.507 |
| ('segmentation', 'fcn8-small') |        0.467 |          0.564 |                         0.546 |        0.579 |
| ('segmentation', 'unet-nano')  |        0.465 |          0.517 |                         0.547 |        0.569 |
| ('segmentation', 'unet-small') |        0.479 |          0.565 |                         0.577 |        0.592 |

## common_segcover: seeds per cell

|                                |   AlphaEarth |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:-------------------------------|-------------:|---------------:|------------------------------:|-------------:|
| ('segmentation', 'fcn8-nano')  |            1 |              1 |                             1 |            1 |
| ('segmentation', 'fcn8-small') |            1 |              1 |                             1 |            1 |
| ('segmentation', 'unet-nano')  |            1 |              1 |                             1 |            1 |
| ('segmentation', 'unet-small') |            3 |              3 |                             1 |            3 |

## own_L: pooled kappa, mean over seeds

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |        0.527 |          0.383 |          0.537 |                       nan     |        0.523 |
| ('classification', 'mobilenet-nano')    |        0.551 |          0.571 |          0.581 |                       nan     |        0.596 |
| ('classification', 'mobilenet-small')   |        0.543 |          0.571 |          0.615 |                       nan     |        0.598 |
| ('classification', 'resnet-nano')       |        0.551 |          0.542 |          0.561 |                       nan     |        0.554 |
| ('classification', 'resnet-small')      |        0.534 |          0.552 |          0.559 |                       nan     |        0.549 |
| ('classification', 'shallow_cnn-nano')  |        0.502 |          0.515 |          0.539 |                       nan     |        0.547 |
| ('classification', 'shallow_cnn-small') |        0.524 |          0.551 |          0.574 |                       nan     |        0.531 |
| ('segmentation', 'fcn8-nano')           |        0.441 |        nan     |          0.48  |                         0.537 |        0.475 |
| ('segmentation', 'fcn8-small')          |        0.467 |        nan     |          0.544 |                         0.52  |        0.545 |
| ('segmentation', 'unet-nano')           |        0.465 |        nan     |          0.496 |                         0.536 |        0.537 |
| ('segmentation', 'unet-small')          |        0.479 |        nan     |          0.541 |                         0.549 |        0.556 |

## own_L: seeds per cell

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-nano')    |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-small')   |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'resnet-nano')       |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'resnet-small')      |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-nano')  |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-small') |            1 |              1 |              1 |                           nan |            1 |
| ('segmentation', 'fcn8-nano')           |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'fcn8-small')          |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-nano')           |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-small')          |            3 |            nan |              3 |                             1 |            3 |

## full: pooled kappa, mean over seeds

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |        0.501 |          0.396 |          0.468 |                       nan     |        0.537 |
| ('classification', 'mobilenet-nano')    |        0.543 |          0.591 |          0.464 |                       nan     |        0.614 |
| ('classification', 'mobilenet-small')   |        0.544 |          0.588 |          0.5   |                       nan     |        0.611 |
| ('classification', 'resnet-nano')       |        0.525 |          0.568 |          0.478 |                       nan     |        0.584 |
| ('classification', 'resnet-small')      |        0.522 |          0.578 |          0.446 |                       nan     |        0.572 |
| ('classification', 'shallow_cnn-nano')  |        0.485 |          0.522 |          0.444 |                       nan     |        0.576 |
| ('classification', 'shallow_cnn-small') |        0.501 |          0.568 |          0.471 |                       nan     |        0.552 |
| ('segmentation', 'fcn8-nano')           |        0.429 |        nan     |          0.475 |                         0.461 |        0.507 |
| ('segmentation', 'fcn8-small')          |        0.479 |        nan     |          0.547 |                         0.453 |        0.566 |
| ('segmentation', 'unet-nano')           |        0.485 |        nan     |          0.496 |                         0.473 |        0.563 |
| ('segmentation', 'unet-small')          |        0.471 |        nan     |          0.545 |                         0.496 |        0.573 |

## full: seeds per cell

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-nano')    |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-small')   |            3 |              3 |              3 |                           nan |            3 |
| ('classification', 'resnet-nano')       |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'resnet-small')      |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-nano')  |            1 |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-small') |            1 |              1 |              1 |                           nan |            1 |
| ('segmentation', 'fcn8-nano')           |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'fcn8-small')          |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-nano')           |            1 |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-small')          |            3 |            nan |              3 |                             1 |            3 |

