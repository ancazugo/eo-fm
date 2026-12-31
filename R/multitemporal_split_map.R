# multitemporal_split_map.R ─ The multitemporal split's areas on one world map.
#
#     Rscript R/multitemporal_split_map.R <aoi_table.csv>
#
# The CSV is data/global_split_design/aoi_table.parquet's aoi, source, lat, lon,
# km2 and split columns (slides/csdg2026/render_temporal_maps.sh writes it; R
# here has no parquet reader). Drawn as the twin of split_world_map.R: the same
# Equal Earth land, borders and dot ring, with the dot coloured by split and
# sized by labelled area.
#
# Figures written to plots/dataset/ (PNG):
#   multitemporal_split_world_map

source("R/constants.R")

suppressPackageStartupMessages({
  library(dplyr)
  library(sf)
  library(readr)
  library(scales)
})

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)

EQUAL_EARTH <- "+proj=eqearth"
LAND_FILL  <- "grey93"
BORDER_COL <- "grey55"
BORDER_LW  <- 0.22

SPLIT_LABELS <- c(train = "Train", val = "Validation", test_B = "Test B (held-out areas)",
                  test_A = "Test A (So2Sat cultural-10)")
SPLIT_FILL <- c(train = "grey62", val = "#E8A33D", test_B = "#C8433A", test_A = "#1F1F1F")

world <- spData::world |>
  filter(name_long != "Antarctica") |>
  st_transform(EQUAL_EARTH)
bb <- as.numeric(st_bbox(world))
xlim <- bb[c(1, 3)] + c(-1, 1) * 0.018 * diff(bb[c(1, 3)])
ylim <- bb[c(2, 4)] + c(-1, 1) * 0.032 * diff(bb[c(2, 4)])

aois <- read_csv(args[[1]], show_col_types = FALSE) |>
  filter(split %in% names(SPLIT_LABELS)) |>
  # Train first, so the held-out dots draw on top of it.
  mutate(split = factor(split, levels = names(SPLIT_LABELS))) |>
  arrange(split) |>
  st_as_sf(coords = c("lon", "lat"), crs = 4326) |>
  st_transform(EQUAL_EARTH)
xy <- st_coordinates(aois)
dots <- aois |> st_drop_geometry() |> mutate(X = xy[, 1], Y = xy[, 2])

n_split <- table(dots$split)
split_key <- setNames(sprintf("%s: %s areas", SPLIT_LABELS[names(n_split)],
                              comma(as.integer(n_split))), names(n_split))

p <- ggplot() +
  geom_sf(data = world, fill = LAND_FILL, colour = BORDER_COL, linewidth = BORDER_LW) +
  geom_point(data = dots, aes(x = X, y = Y, size = km2, colour = split), shape = 19,
             alpha = 0.9) +
  geom_point(data = dots, aes(x = X, y = Y, size = km2),
             shape = 21, fill = NA, colour = "grey20", stroke = 0.2) +
  scale_colour_manual(values = SPLIT_FILL, labels = split_key, name = NULL,
                      guide = guide_legend(order = 1, nrow = 2, override.aes = list(
                        size = 4, shape = 21, fill = unname(SPLIT_FILL),
                        colour = "grey20", stroke = 0.4))) +
  scale_size(range = c(0.6, 5), transform = "sqrt", breaks = c(10, 100, 1000),
             labels = label_number(big.mark = ",", suffix = " km²"), name = NULL,
             guide = guide_legend(order = 2)) +
  coord_sf(crs = EQUAL_EARTH, xlim = xlim, ylim = ylim, expand = FALSE) +
  theme_eofm_map() +
  theme(legend.position = "bottom", legend.box = "horizontal",
        legend.text = element_text(size = 11),
        legend.margin = margin(t = 0, b = 0))

save_plot(p, "multitemporal_split_world_map", width = 11, height = 5.8,
          subdir = PLOT_DIR_DATASET)
