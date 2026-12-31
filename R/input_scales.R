# input_scales.R ─ Where one segmentation tile and one classification patch sit
# in a city: the So2Sat labels over satellite imagery, with the two outlined.
#
#     Rscript R/input_scales.R --city Nairobi --grid-id 736 \
#         --patch 000012 --dataset testing [--size 8000] --name <stem>
#
# The overview half of the "two ways to read a city" figure. The zoom panels
# beside it are R/embedding_raster.R's (--labels --grid-id / --patch over
# Google.Satellite) and src/embedding_rgb.py's (`image` on the extracted .npy),
# so this script draws only the context: a --size metre square centred on the
# tile, the city's labelled patches over the imagery, the 1280 m tile outlined
# in the split-grid amber and the 320 m patch in white. The two outline colours
# are the ones embedding_raster.R already uses for the grid and patch overlays,
# so a reader who has seen those figures reads these the same way.
#
# Figures written to plots/rasters/ (PNG).

source("R/embedding_raster.R")

TILE_COL  <- GRID_OVERLAY_COL      # the split-grid amber
PATCH_COL <- "#ffffff"
OUTLINE_LW <- 1.1

input_scales_plot <- function(city, grid_id, patch, dataset = NULL, size = 8000,
                              basemap = "Google.Satellite", panel_in = 6.5) {
  tile <- grid_frame(city, grid_id)
  pf <- patch_frame(city, patch, dataset)
  cx <- mean(tile$bb[c("xmin", "xmax")])
  cy <- mean(tile$bb[c("ymin", "ymax")])
  e <- c(xmin = cx - size / 2, xmax = cx + size / 2,
         ymin = cy - size / 2, ymax = cy + size / 2)

  # The labels over the imagery, exactly as `--labels --bbox --basemap` draws
  # them: the frame goes in as degrees and comes back as this UTM square.
  ll <- sf::st_bbox(sf::st_transform(sf::st_as_sfc(sf::st_bbox(e, crs = tile$crs)), 4326))
  p <- lcz_patch_plot(city, bbox = as.numeric(ll[c("xmin", "ymin", "xmax", "ymax")]),
                      basemap = basemap, scalebar = TRUE, panel_in = panel_in,
                      fill_alpha = LABEL_FILL_ALPHA_BASEMAP)

  # The patch is its polygon (rotated ~1.6 degrees off the UTM axes), the tile
  # its cell -- both in the frame's own CRS, so neither is reprojected.
  pxy <- sf::st_coordinates(sf::st_geometry(pf$patches))
  b <- tile$bb
  q <- p +
    annotate("rect", xmin = b[["xmin"]], xmax = b[["xmax"]], ymin = b[["ymin"]],
             ymax = b[["ymax"]], fill = NA, colour = TILE_COL, linewidth = OUTLINE_LW) +
    annotate("polygon", x = pxy[, "X"], y = pxy[, "Y"], fill = NA,
             colour = PATCH_COL, linewidth = OUTLINE_LW)
  attr(q, "eo_aspect") <- attr(p, "eo_aspect")
  q
}

if (sys.nframe() == 0L && !interactive()) {
  suppressPackageStartupMessages(library(argparse))
  parser <- ArgumentParser(description = "A tile and a patch in their city.")
  parser$add_argument("--city", required = TRUE)
  parser$add_argument("--grid-id", required = TRUE, type = "integer", dest = "grid_id")
  parser$add_argument("--patch", required = TRUE)
  parser$add_argument("--dataset", default = NULL,
                      help = "split disambiguating --patch (patch_id restarts in each)")
  parser$add_argument("--size", type = "double", default = 8000,
                      help = "side of the square frame, metres")
  parser$add_argument("--name", required = TRUE, help = "output stem under plots/rasters/")
  parser$add_argument("--width", type = "double", default = 6.5)
  args <- parser$parse_args()
  p <- input_scales_plot(args$city, args$grid_id, args$patch, args$dataset,
                         size = args$size, panel_in = args$width)
  save_embedding_raster(p, args$name, width = args$width)
}
