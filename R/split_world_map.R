# split_world_map.R ─ The 52 So2Sat cities on one world map, by their role in
# the culture-10 split.
#
#     Rscript R/split_world_map.R
#
# Run from the repo root so .Renviron (DATA_DIR) and the relative plots/ path
# resolve. Shared constants and the save helper live in R/constants.R.
#
# The question it answers is the one the per-city split_maps.R panels cannot:
# *which cities* does a culture-10 model never see? It is drawn to read as the
# plain twin of plotting.R's so2sat_city_map_pies_regional: the same Equal Earth
# land, borders and graticule, and the same city dot -- black for training,
# white for held out (ROLE_DOT_FILL), sized by patch count on the same sqrt
# scale -- with the class pies taken away and the ten held-out cities named.
# The two figures sit on consecutive slides, so a reader who learned the dot
# code on the first reads the second without a new key.
#
# Under the gridded split every one of these cities contributes training
# patches, so the same map with all-black dots would be the honest picture of
# that split -- which is the argument for not drawing it.
#
# Figures written to plots/dataset/ (PNG):
#   split_world_map_cultural

source("R/constants.R")

suppressPackageStartupMessages({
  library(sf)
  library(readr)
  library(scales)
})

EQUAL_EARTH <- "+proj=eqearth"   # as plotting.R: a proj4 string, not an authority code

# plotting.R's land and borders, so the two maps match edge for edge.
LAND_FILL  <- "grey93"
BORDER_COL <- "grey55"
BORDER_LW  <- 0.22
SIZE_BREAKS <- c(10, 1000, 10000, 30000)

world <- spData::world |>
  filter(name_long != "Antarctica") |>
  st_transform(EQUAL_EARTH)
bb <- as.numeric(st_bbox(world))
xlim <- bb[c(1, 3)] + c(-1, 1) * 0.018 * diff(bb[c(1, 3)])
ylim <- bb[c(2, 4)] + c(-1, 1) * 0.032 * diff(bb[c(2, 4)])

cities <- read_csv(CITY_SUMMARY_CSV, show_col_types = FALSE) |>
  mutate(split = factor(ROLE_LABELS[role], levels = ROLE_LABELS)) |>
  st_as_sf(coords = c("lon", "lat"), crs = 4326) |>
  st_transform(EQUAL_EARTH)
xy <- st_coordinates(cities)
dots <- cities |> st_drop_geometry() |> mutate(X = xy[, 1], Y = xy[, 2])

n_role <- table(dots$split)
role_key <- setNames(sprintf("%s (%d cities)", names(n_role), as.integer(n_role)),
                     names(n_role))

p <- ggplot() +
  geom_sf(data = world, fill = LAND_FILL, colour = BORDER_COL, linewidth = BORDER_LW) +
  # The pie map's dot, drawn the same way: a solid body coloured by split under
  # a thin dark ring that keeps the white (held-out) dots legible on pale land.
  geom_point(data = dots, aes(x = X, y = Y, size = n_total, colour = split), shape = 19) +
  geom_point(data = dots, aes(x = X, y = Y, size = n_total),
             shape = 21, fill = NA, colour = "grey20", stroke = 0.3) +
  # Every city is in the repel data -- training ones with an empty label -- so
  # the names steer round all 52 dots, not just the ten they belong to.
  ggrepel::geom_text_repel(
    data = dots, aes(x = X, y = Y, label = ifelse(split == ROLE_LABELS[["val_test"]],
                                                  city_label, "")),
    colour = "grey15", size = 3.4, seed = 7, fontface = "bold",
    bg.colour = "white", bg.r = 0.12,
    min.segment.length = 0, segment.colour = "grey35", segment.size = 0.25,
    box.padding = 0.55, point.padding = 0.45, force = 2, max.overlaps = Inf) +
  scale_colour_manual(values = ROLE_DOT_FILL, labels = role_key, name = NULL,
                      guide = guide_legend(order = 1, override.aes = list(
                        size = 4, shape = 21, fill = unname(ROLE_DOT_FILL),
                        colour = "grey20", stroke = 0.4))) +
  scale_size(range = c(1.2, 6), transform = "sqrt", breaks = SIZE_BREAKS,
             labels = label_number(big.mark = ","), name = "# of Patches",
             guide = guide_legend(order = 2)) +
  coord_sf(crs = EQUAL_EARTH, xlim = xlim, ylim = ylim, expand = FALSE) +
  theme_eofm_map() +
  theme(legend.position = "bottom", legend.box = "horizontal",
        legend.text = element_text(size = 11),
        legend.margin = margin(t = 0, b = 0))

save_plot(p, "split_world_map_cultural", width = 11, height = 5.8,
          subdir = PLOT_DIR_DATASET)
