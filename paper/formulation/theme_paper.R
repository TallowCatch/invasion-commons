# Shared journal (GraphPad-Prism-like) style for the formulation figures. Sourced by fig_*.R.
# White background, no grid, black axis lines with outward ticks, bold black axis titles, Arial,
# markers filled with a thin black outline, shaded bands for curves.

invisible(Sys.setlocale("LC_CTYPE", "en_US.UTF-8"))  # Greek letters need UTF-8
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(readr); library(patchwork)
})

FONT <- "Arial"
pal <- list(blue = "#2a78d6", orange = "#eb6834", aqua = "#1baf7a", grey = "#8a8984", ink = "black",
            ink2 = "#3d3d3a", light = "#e6e5e1")
# ordered quantity (share of random looks): one hue, light to dark
eps_ramp <- c("#f2a27c", "#eb6834", "#c2481a", "#8c3110", "#4a1907")

theme_paper <- function(base_size = 9) {
  theme_classic(base_size = base_size, base_family = FONT) +
    theme(plot.background = element_rect(fill = "white", colour = NA),
          panel.background = element_rect(fill = "white", colour = NA),
          axis.line = element_line(colour = "black", linewidth = 0.6, lineend = "square"),
          axis.ticks = element_line(colour = "black", linewidth = 0.6),
          axis.ticks.length = unit(3.5, "pt"),
          axis.text = element_text(colour = "black", size = base_size * 0.9),
          axis.title = element_text(colour = "black", face = "bold", size = base_size),
          plot.title = element_text(colour = "black", face = "bold", size = base_size * 1.05, hjust = 0,
                                    margin = margin(b = 5)),
          plot.subtitle = element_text(colour = pal$ink2, size = base_size * 0.8, margin = margin(b = 6)),
          plot.title.position = "plot",
          legend.title = element_blank(), legend.background = element_blank(), legend.key = element_blank(),
          legend.text = element_text(colour = "black", size = base_size * 0.82),
          legend.key.width = unit(16, "pt"), legend.key.height = unit(10, "pt"),
          strip.background = element_blank(), strip.text = element_text(face = "bold", colour = "black"))
}

save_fig <- function(p, stem, width, height) {
  ggsave(paste0("paper/formulation/", stem, ".pdf"), p, width = width, height = height, device = cairo_pdf)
  ggsave(paste0("paper/formulation/", stem, ".png"), p, width = width, height = height, dpi = 220, bg = "white",
         device = ragg::agg_png)
}
