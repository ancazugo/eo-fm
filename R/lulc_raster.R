# lulc_raster.R ─ A land-cover GeoTIFF over a lon/lat ROI, framed like the LCZ maps.
#
#     Rscript R/lulc_raster.R --product worldcover   --input <file.tif> \
#         --bbox <W,S,E,N> --name <stem> [--legend]
#     Rscript R/lulc_raster.R --product dynamicworld --input <file.tif> ...
#
# The companion of R/lcz_raster.R for the two global land-cover products
# (src/download_lulc_clips.py fetches both onto one grid). It exists to make one
# point next to an LCZ map of the same box: in a land-use / land-cover legend a
# city is a single class -- WorldCover's "Built-up", Dynamic World's "Built" --
# where the LCZ scheme has ten.
#
# The frame is lcz_raster.R's, borrowed rather than copied: the ROI read, the
# geographic aspect, the three coordinate labels per axis, the scale bar and the
# bare class-mix strip under the map, so a land-cover panel and an LCZ panel of
# the same --bbox line up edge for edge. What differs is only the class table,
# and each product keeps its own published colours -- recolouring WorldCover in
# LCZ hues would invite exactly the class-for-class reading the figure argues
# against.
#
# Figures written to plots/maps/ (PNG).

source("R/lcz_raster.R")

# Published class tables. WorldCover: ESA WorldCover v200 Product User Manual
# (transcribed in lczkit/docs/references/tables/esa_worldcover_classes.md).
# Dynamic World: the `label` band of GOOGLE/DYNAMICWORLD/V1 and its documented
# visualisation palette (Brown et al. 2022, Sci. Data 9, 251).
LULC_TABLES <- list(
  worldcover = tibble::tribble(
    ~code, ~name,                      ~colour,
    10L,   "Tree cover",               "#006400",
    20L,   "Shrubland",                "#ffbb22",
    30L,   "Grassland",                "#ffff4c",
    40L,   "Cropland",                 "#f096ff",
    50L,   "Built-up",                 "#fa0000",
    60L,   "Bare / sparse vegetation", "#b4b4b4",
    70L,   "Snow and ice",             "#f0f0f0",
    80L,   "Permanent water bodies",   "#0064c8",
    90L,   "Herbaceous wetland",       "#0096a0",
    95L,   "Mangroves",                "#00cf75",
    100L,  "Moss and lichen",          "#fae6a0"),
  dynamicworld = tibble::tribble(
    ~code, ~name,                ~colour,
    0L,    "Water",              "#419bdf",
    1L,    "Trees",              "#397d49",
    2L,    "Grass",              "#88b053",
    3L,    "Flooded vegetation", "#7a87c6",
    4L,    "Crops",              "#e49635",
    5L,    "Shrub and scrub",    "#dfc35a",
    6L,    "Built",              "#c4281b",
    7L,    "Bare",               "#a59b8f",
    8L,    "Snow and ice",       "#b39fe1")
)
# The value each product writes where it has nothing to say. Dynamic World's
# label 0 is water, so its clip uses 255 (see download_lulc_clips.py).
LULC_NODATA <- c(worldcover = 0L, dynamicworld = 255L)

#' Shares of each class in the ROI, keyed and ordered by the product's table.
lulc_shares <- function(rc, table, nodata) {
  f <- terra::freq(rc)
  f <- f[!is.na(f$value) & f$value != nodata, ]
  if (!nrow(f)) stop("Every cell is nodata.", call. = FALSE)
  code <- as.integer(f$value)
  bad <- setdiff(code, table$code)
  if (length(bad)) {
    stop("Raster holds values outside the product's legend: ",
         paste(bad, collapse = ", "), call. = FALSE)
  }
  tibble::tibble(code = code, n = as.numeric(f$count)) |>
    arrange(match(code, table$code)) |>
    mutate(key = factor(table$name[match(code, table$code)], levels = table$name),
           share = n / sum(n))
}

lulc_raster_plot <- function(path, bbox, product, legend = FALSE, legend_ncol = 3,
                             scalebar = TRUE, digits = 1,
                             x_axis = c("bottom", "top"), panel_in = 6.5,
                             max_cells = 4e6) {
  x_axis <- match.arg(x_axis)
  table  <- LULC_TABLES[[product]]
  nodata <- LULC_NODATA[[product]]
  rc <- read_lcz_roi(path, bbox, max_cells = max_cells)

  d <- terra::as.data.frame(rc, xy = TRUE, na.rm = FALSE)
  names(d)[3] <- "code"
  d$code[!is.na(d$code) & d$code == nodata] <- NA
  present <- table$code[table$code %in% unique(d$code)]
  d$key <- factor(table$name[match(d$code, table$code)], levels = table$name)

  e   <- as.vector(terra::ext(rc))
  inf <- lcz_scale_info(rc)
  brk <- function(lo, hi) c(lo, (lo + hi) / 2, hi)
  cell_m <- terra::res(rc) * inf$m_per_x * c(1, inf$ratio)
  pal <- setNames(table$colour, table$name)

  p <- ggplot(d, aes(x = x, y = y, fill = key)) +
    geom_raster() +
    scale_fill_manual(values = pal, breaks = table$name[table$code %in% present],
                      name = NULL, drop = TRUE, na.value = LCZ_NODATA_COLOUR)
  if (scalebar) {
    p <- p + scalebar_layers(rc, corner = "br", panel_in = panel_in, resolution = cell_m)
  }
  p <- p +
    coord_fixed(ratio = inf$ratio, expand = FALSE,
                xlim = e[c("xmin", "xmax")], ylim = e[c("ymin", "ymax")]) +
    scale_x_continuous(breaks = brk(e[["xmin"]], e[["xmax"]]),
                       labels = degree_labeller(rc, "x", digits), position = x_axis) +
    scale_y_continuous(breaks = brk(e[["ymin"]], e[["ymax"]]),
                       labels = degree_labeller(rc, "y", digits)) +
    theme_eofm() +
    theme(axis.title = element_blank(), panel.grid = element_blank(),
          plot.margin = margin(6, 22, 6, 8),
          panel.background = element_rect(fill = LCZ_NODATA_COLOUR, colour = NA),
          legend.position = if (legend) "bottom" else "none",
          legend.text = element_text(size = LEGEND_TEXT_PT)) +
    guides(fill = guide_legend(ncol = legend_ncol, byrow = TRUE))

  attr(p, "aspect") <- inf$ratio * (e[["ymax"]] - e[["ymin"]]) / (e[["xmax"]] - e[["xmin"]])
  attr(p, "nclass") <- length(present)
  attr(p, "shares") <- lulc_shares(rc, table, nodata)
  attr(p, "palette") <- pal
  p
}

save_lulc_raster <- function(path, bbox, product, name, width = 7, legend = FALSE,
                             dpi = 400, x_axis = "top", bar = TRUE, ...) {
  legend_ncol <- max(1, min(3, floor(width / 2.2)))
  p <- lulc_raster_plot(path, bbox, product, legend = legend, legend_ncol = legend_ncol,
                        x_axis = x_axis, panel_in = max(1, width - 0.81), ...)
  height <- width * attr(p, "aspect")
  if (legend) height <- height + ceiling(attr(p, "nclass") / legend_ncol) * 0.18 + 0.1
  if (bar) {
    # The same bare class-mix strip lcz_raster.R puts under its maps, in the
    # product's own colours and legend order.
    strip <- composition_bar(attr(p, "shares"), attr(p, "palette"), horizontal = TRUE,
                             labels = FALSE, side = "bottom") +
      theme(plot.margin = margin(4, 22, 0, 8))
    thick <- DIST_THICKNESS * width
    p <- p / strip + plot_layout(heights = c(height, thick)) + transparent_patchwork()
    height <- height + thick
  }
  save_plot(p, name, width = width, height = height, dpi = dpi, subdir = PLOT_DIR_MAPS)
}

if (sys.nframe() == 0L && !interactive()) {
  suppressPackageStartupMessages(library(argparse))
  parser <- ArgumentParser(description = "Plot a land-cover GeoTIFF over a lon/lat ROI.")
  parser$add_argument("--product", required = TRUE, choices = names(LULC_TABLES))
  parser$add_argument("--input", required = TRUE)
  parser$add_argument("--bbox", required = TRUE, help = "west,south,east,north in degrees")
  parser$add_argument("--name", required = TRUE, help = "output stem under plots/maps/")
  parser$add_argument("--legend", action = "store_true")
  parser$add_argument("--no-bar", action = "store_true", dest = "no_bar")
  parser$add_argument("--width", type = "double", default = 7)
  parser$add_argument("--max-cells", type = "double", default = 4e6, dest = "max_cells")
  argv <- commandArgs(trailingOnly = TRUE)
  glue <- which(argv == "--bbox")
  glue <- glue[glue < length(argv) & grepl("^-", argv[pmin(glue + 1L, length(argv))])]
  if (length(glue)) {
    argv[glue] <- paste0(argv[glue], "=", argv[glue + 1L])
    argv <- argv[-(glue + 1L)]
  }
  args <- parser$parse_args(argv)
  bbox <- as.numeric(strsplit(args$bbox, "[, ]+")[[1]])
  save_lulc_raster(args$input, bbox, args$product, args$name, width = args$width,
                   legend = args$legend, bar = !args$no_bar, max_cells = args$max_cells)
}
