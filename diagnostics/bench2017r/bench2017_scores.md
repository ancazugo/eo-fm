# Same-year benchmark 2017: scores from cached probabilities

Written by `src/diagnostics/bench2017_score.py`. Populations: common 18,140 test patches, common_seg 15,678.

## common: pooled kappa, mean over seeds

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|-------------:|
| ('classification', 'linear_probe-nano') |        0.492 |          0.383 |          0.537 |        0.523 |
| ('classification', 'mobilenet-nano')    |        0.559 |          0.571 |          0.581 |        0.596 |
| ('classification', 'mobilenet-small')   |        0.564 |          0.571 |          0.615 |        0.598 |
| ('classification', 'resnet-nano')       |      nan     |          0.542 |          0.561 |        0.554 |
| ('classification', 'resnet-small')      |      nan     |          0.552 |          0.559 |        0.549 |
| ('classification', 'shallow_cnn-nano')  |      nan     |          0.515 |          0.539 |        0.547 |
| ('classification', 'shallow_cnn-small') |      nan     |          0.551 |          0.574 |        0.531 |

## common: seeds per cell

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|-------------:|
| ('classification', 'linear_probe-nano') |            1 |              3 |              3 |            3 |
| ('classification', 'mobilenet-nano')    |            1 |              3 |              3 |            3 |
| ('classification', 'mobilenet-small')   |            1 |              3 |              3 |            3 |
| ('classification', 'resnet-nano')       |          nan |              1 |              1 |            1 |
| ('classification', 'resnet-small')      |          nan |              1 |              1 |            1 |
| ('classification', 'shallow_cnn-nano')  |          nan |              1 |              1 |            1 |
| ('classification', 'shallow_cnn-small') |          nan |              1 |              1 |            1 |

## common_seg: pooled kappa, mean over seeds

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |        0.49  |          0.386 |          0.533 |                       nan     |        0.523 |
| ('classification', 'mobilenet-nano')    |        0.566 |          0.573 |          0.581 |                       nan     |        0.601 |
| ('classification', 'mobilenet-small')   |        0.571 |          0.574 |          0.615 |                       nan     |        0.6   |
| ('classification', 'resnet-nano')       |      nan     |          0.542 |          0.559 |                       nan     |        0.556 |
| ('classification', 'resnet-small')      |      nan     |          0.557 |          0.561 |                       nan     |        0.548 |
| ('classification', 'shallow_cnn-nano')  |      nan     |          0.522 |          0.543 |                       nan     |        0.55  |
| ('classification', 'shallow_cnn-small') |      nan     |          0.556 |          0.571 |                       nan     |        0.534 |
| ('segmentation', 'fcn8-nano')           |      nan     |        nan     |          0.48  |                         0.537 |        0.475 |
| ('segmentation', 'fcn8-small')          |      nan     |        nan     |          0.544 |                         0.52  |        0.545 |
| ('segmentation', 'unet-nano')           |      nan     |        nan     |          0.497 |                         0.536 |        0.537 |
| ('segmentation', 'unet-small')          |        0.482 |        nan     |          0.541 |                         0.549 |        0.556 |

## common_seg: seeds per cell

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-nano')    |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-small')   |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'resnet-nano')       |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'resnet-small')      |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-nano')  |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-small') |          nan |              1 |              1 |                           nan |            1 |
| ('segmentation', 'fcn8-nano')           |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'fcn8-small')          |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-nano')           |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-small')          |            1 |            nan |              3 |                             1 |            3 |

## common_segcover: pooled kappa, mean over seeds

|                                |   AlphaEarth |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:-------------------------------|-------------:|---------------:|------------------------------:|-------------:|
| ('segmentation', 'fcn8-nano')  |      nan     |          0.48  |                         0.537 |        0.476 |
| ('segmentation', 'fcn8-small') |      nan     |          0.544 |                         0.52  |        0.545 |
| ('segmentation', 'unet-nano')  |      nan     |          0.496 |                         0.536 |        0.537 |
| ('segmentation', 'unet-small') |        0.482 |          0.541 |                         0.549 |        0.556 |

## common_segcover: seeds per cell

|                                |   AlphaEarth |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:-------------------------------|-------------:|---------------:|------------------------------:|-------------:|
| ('segmentation', 'fcn8-nano')  |          nan |              1 |                             1 |            1 |
| ('segmentation', 'fcn8-small') |          nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-nano')  |          nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-small') |            1 |              3 |                             1 |            3 |

## own_L: pooled kappa, mean over seeds

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |        0.492 |          0.383 |          0.537 |                       nan     |        0.523 |
| ('classification', 'mobilenet-nano')    |        0.559 |          0.571 |          0.581 |                       nan     |        0.596 |
| ('classification', 'mobilenet-small')   |        0.564 |          0.571 |          0.615 |                       nan     |        0.598 |
| ('classification', 'resnet-nano')       |      nan     |          0.542 |          0.561 |                       nan     |        0.554 |
| ('classification', 'resnet-small')      |      nan     |          0.552 |          0.559 |                       nan     |        0.549 |
| ('classification', 'shallow_cnn-nano')  |      nan     |          0.515 |          0.539 |                       nan     |        0.547 |
| ('classification', 'shallow_cnn-small') |      nan     |          0.551 |          0.574 |                       nan     |        0.531 |
| ('segmentation', 'fcn8-nano')           |      nan     |        nan     |          0.48  |                         0.537 |        0.475 |
| ('segmentation', 'fcn8-small')          |      nan     |        nan     |          0.544 |                         0.52  |        0.545 |
| ('segmentation', 'unet-nano')           |      nan     |        nan     |          0.496 |                         0.536 |        0.537 |
| ('segmentation', 'unet-small')          |        0.482 |        nan     |          0.541 |                         0.549 |        0.556 |

## own_L: seeds per cell

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-nano')    |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-small')   |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'resnet-nano')       |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'resnet-small')      |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-nano')  |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-small') |          nan |              1 |              1 |                           nan |            1 |
| ('segmentation', 'fcn8-nano')           |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'fcn8-small')          |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-nano')           |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-small')          |            1 |            nan |              3 |                             1 |            3 |

## full: pooled kappa, mean over seeds

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |        0.474 |          0.396 |          0.468 |                       nan     |        0.537 |
| ('classification', 'mobilenet-nano')    |        0.543 |          0.591 |          0.464 |                       nan     |        0.614 |
| ('classification', 'mobilenet-small')   |        0.574 |          0.588 |          0.5   |                       nan     |        0.611 |
| ('classification', 'resnet-nano')       |      nan     |          0.568 |          0.478 |                       nan     |        0.584 |
| ('classification', 'resnet-small')      |      nan     |          0.578 |          0.446 |                       nan     |        0.572 |
| ('classification', 'shallow_cnn-nano')  |      nan     |          0.522 |          0.444 |                       nan     |        0.576 |
| ('classification', 'shallow_cnn-small') |      nan     |          0.568 |          0.471 |                       nan     |        0.552 |
| ('segmentation', 'fcn8-nano')           |      nan     |        nan     |          0.475 |                         0.461 |        0.507 |
| ('segmentation', 'fcn8-small')          |      nan     |        nan     |          0.547 |                         0.453 |        0.566 |
| ('segmentation', 'unet-nano')           |      nan     |        nan     |          0.496 |                         0.473 |        0.563 |
| ('segmentation', 'unet-small')          |        0.472 |        nan     |          0.545 |                         0.496 |        0.573 |

## full: seeds per cell

|                                         |   AlphaEarth |   Sentinel-1/2 |   Tessera v1.1 |   Tessera v1.1, gaps as zeros |   Tessera v2 |
|:----------------------------------------|-------------:|---------------:|---------------:|------------------------------:|-------------:|
| ('classification', 'linear_probe-nano') |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-nano')    |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'mobilenet-small')   |            1 |              3 |              3 |                           nan |            3 |
| ('classification', 'resnet-nano')       |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'resnet-small')      |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-nano')  |          nan |              1 |              1 |                           nan |            1 |
| ('classification', 'shallow_cnn-small') |          nan |              1 |              1 |                           nan |            1 |
| ('segmentation', 'fcn8-nano')           |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'fcn8-small')          |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-nano')           |          nan |            nan |              1 |                             1 |            1 |
| ('segmentation', 'unet-small')          |            1 |            nan |              3 |                             1 |            3 |

