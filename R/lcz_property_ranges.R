# lcz_property_ranges.R ─ What one "built-up" class hides: the ten built LCZs'
# published property ranges, side by side.
#
#     Rscript R/lcz_property_ranges.R [--table <stewart_oke_2012_properties.md>]
#
# Reads the hand-checked transcription of Stewart & Oke (2012), Table 3, kept in
# the sibling lczkit repo (docs/references/tables/stewart_oke_2012_properties.md),
# and draws one panel per property with a bar per built zone spanning its
# published min-max, in the zone's LCZ colour. A global land-cover map files all
# ten rows under one class; the figure is the argument that they are not one
# thing to the urban climate.
#
# Ranges with no published bound are open, not missing: "> 25 m" has no maximum
# and "< 10 %" no minimum. An absent minimum starts at the axis floor (every
# property here is non-negative); an absent maximum runs to the panel's ceiling
# and ends in an arrow, so an open range never reads as a measured one. The
# table's own convention -- adjacent classes' ranges overlap -- is kept as is.
#
# Figures written to plots/dataset/ (PNG):
#   lcz_built_property_ranges

source("R/constants.R")

suppressPackageStartupMessages({
  library(readr)
  library(tidyr)
  library(stringr)
})

args <- commandArgs(trailingOnly = TRUE)
TABLE_MD <- if ("--table" %in% args) args[which(args == "--table") + 1] else
  file.path("..", "lczkit", "docs", "references", "tables",
            "stewart_oke_2012_properties.md")

# Which columns to show, their panel titles, and each axis's ceiling. A ceiling
# is where an open range's arrow stops, so it sits just past the largest bound
# the table actually gives.
PROPS <- tibble::tribble(
  ~stem,                                   ~label,                          ~ceiling,
  "Sky view factor",                       "Sky view factor",               1,
  "Aspect ratio",                          "Height-to-width ratio",         3,
  "Building surface fraction %",           "Building fraction (%)", 100,
  "Impervious surface fraction %",         "Impervious fraction (%)", 100,
  "Height of roughness elements m",        "Roughness height (m)", 35,
  "Anthropogenic heat output W/m²",        "Anthropogenic heat (W m⁻²)",    400
)

read_stewart_table <- function(path) {
  if (!file.exists(path)) {
    stop("No Stewart & Oke table at ", path, ". Pass --table, or check out the ",
         "lczkit repo next to this one.", call. = FALSE)
  }
  lines <- readLines(path, encoding = "UTF-8", warn = FALSE)
  rows <- lines[str_detect(lines, "^\\|")]
  cells <- str_split(str_remove_all(rows, "^\\||\\|$"), "\\|")
  header <- str_trim(cells[[1]])
  body <- cells[-(1:2)]                      # drop the header and its :--- rule
  df <- as.data.frame(do.call(rbind, lapply(body, str_trim)), stringsAsFactors = FALSE)
  names(df) <- header
  df
}

tbl <- read_stewart_table(TABLE_MD)

long <- purrr::map(seq_len(nrow(PROPS)), function(i) {
  p <- PROPS[i, ]
  tibble(lcz = tbl$LCZ,
         lo = suppressWarnings(as.numeric(tbl[[paste0(p$stem, " (min)")]])),
         hi = suppressWarnings(as.numeric(tbl[[paste0(p$stem, " (max)")]])),
         prop = p$label, ceiling = p$ceiling)
}) |>
  purrr::list_rbind() |>
  mutate(alt_code = str_remove(lcz, "^LCZ ")) |>
  filter(alt_code %in% as.character(1:10)) |>
  mutate(open_hi = is.na(hi),
         lo = coalesce(lo, 0),
         hi = coalesce(hi, ceiling),
         zone = factor(LCZ_TABLE$alt_name[match(alt_code, LCZ_TABLE$alt_code)],
                       levels = rev(LCZ_TABLE$alt_name[1:10])),
         prop = factor(prop, levels = PROPS$label))

if (anyNA(long$zone)) stop("Unrecognised LCZ row in ", TABLE_MD, call. = FALSE)

fill_cols <- setNames(LCZ_TABLE$colour, LCZ_TABLE$alt_name)
# The two near-white built colours (8 grey, 9 peach) need an edge on a light
# ground; the darker ones do not, so the outline is drawn only where it helps.
edge_cols <- ifelse(vapply(fill_cols, function(h) sum(col2rgb(h)) > 520, logical(1)),
                    "#9c978e", NA)

p <- ggplot(long, aes(y = zone)) +
  geom_blank(aes(x = 0)) +
  geom_blank(aes(x = ceiling)) +
  geom_segment(data = filter(long, open_hi),
               aes(x = lo, xend = hi, yend = zone, colour = zone),
               linewidth = 0.6, arrow = grid::arrow(length = grid::unit(0.09, "in"),
                                                    type = "closed")) +
  geom_rect(aes(xmin = lo, xmax = ifelse(open_hi, lo + (hi - lo) * 0.82, hi),
                ymin = as.integer(zone) - 0.36, ymax = as.integer(zone) + 0.36,
                fill = zone, colour = zone), linewidth = 0.3) +
  scale_fill_manual(values = fill_cols, guide = "none") +
  scale_colour_manual(values = ifelse(is.na(edge_cols), fill_cols, edge_cols),
                      guide = "none") +
  facet_wrap(~prop, ncol = 3, scales = "free_x") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.04))) +
  labs(x = NULL, y = NULL) +
  theme_eofm(base_size = 13) +
  theme(panel.grid.major.y = element_blank(),
        panel.spacing.x = grid::unit(1.2, "lines"),
        panel.spacing.y = grid::unit(1.0, "lines"),
        strip.text = element_text(hjust = 0, size = 12.5),
        axis.text.y = element_text(size = 11, colour = "grey15"))

save_plot(p, "lcz_built_property_ranges", width = 11.5, height = 5.6,
          subdir = PLOT_DIR_DATASET)
