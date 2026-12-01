# Appendix: learning curves for the stronger-adversary arms (X11, X7). Harvest, N = 7, k = 2, F = 1, 1e8 steps.
# Data: fig_curves_data.csv (experiments/socialjax/export_adversaries_data.py): one row per PPO update per run.
# Thin lines: single runs; thick: mean over runs. Both smoothed with a centred running mean over 9 updates (2.3M steps).
# Run from the repository root:  Rscript paper/formulation/fig_curves.R

invisible(Sys.setlocale("LC_CTYPE", "en_US.UTF-8"))
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(readr); library(patchwork); library(tidyr)
})

d <- read_csv("paper/formulation/fig_curves_data.csv", show_col_types = FALSE)
blue <- "#2a78d6"; orange <- "#eb6834"; aqua <- "#1baf7a"; grey <- "#8a8984"
ink <- "#0b0b0b"; ink2 <- "#52514e"; paper <- "#fcfcfb"

roll <- function(x, k = 9) as.numeric(stats::filter(x, rep(1 / k, k), sides = 2))
d <- d |> group_by(arm, seed) |> arrange(steps, .by_group = TRUE) |>
  mutate(apples_s = roll(apples), alive_s = roll(alive)) |> ungroup() |> filter(!is.na(apples_s))

fk_lab <- c("full knowledge, eps = 0 (repeat offenders)" = "ε = 0", "full knowledge, eps = 0.5" = "ε = 0.5",
            "full knowledge, eps = 0.7" = "ε = 0.7", "full knowledge, eps = 0.9" = "ε = 0.9",
            "full knowledge, random" = "ε = 1 (random)")
# sequential single hue for an ordered quantity (share of random looks)
fk_col <- setNames(c("#f0a07a", "#eb6834", "#c2481a", "#8c3110", "#4a1907"), fk_lab)
pc_lab <- c("hidden, repeat offenders" = "repeat offenders, catches private",
            "public catches, repeat offenders" = "repeat offenders, catches public",
            "public catches, random" = "random, catches public")
pc_col <- setNames(c(grey, aqua, blue), pc_lab)

theme_paper <- theme_minimal(base_size = 9, base_family = "Helvetica") +
  theme(plot.background = element_rect(fill = paper, colour = NA),
        panel.background = element_rect(fill = paper, colour = NA),
        panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        panel.grid.major.y = element_line(colour = "#ecebe7", linewidth = 0.4),
        axis.line = element_line(colour = "#c9c8c3", linewidth = 0.4),
        axis.ticks = element_line(colour = "#c9c8c3", linewidth = 0.4),
        axis.text = element_text(colour = ink2, size = 7.5), axis.title = element_text(colour = ink2, size = 8),
        plot.title = element_text(colour = ink, size = 9.5), legend.title = element_blank(),
        legend.text = element_text(size = 7, colour = ink), legend.key.width = unit(14, "pt"),
        legend.background = element_blank())

curve_panel <- function(sub, labs_map, cols, y, ylab, title, ylim, legend = NULL) {
  sub <- sub |> mutate(group = factor(labs_map[label], labs_map))
  m <- sub |> group_by(group, steps) |> summarise(v = mean(.data[[y]]), .groups = "drop")
  ggplot(sub, aes(steps / 1e6, .data[[y]], colour = group)) +
    geom_line(aes(group = interaction(group, seed)), linewidth = 0.3, alpha = 0.45) +
    geom_line(data = m, aes(y = v), linewidth = 0.95) +
    scale_colour_manual(values = cols) +
    scale_x_continuous(breaks = seq(0, 100, 25)) + coord_cartesian(ylim = ylim) +
    labs(title = title, x = "environment steps (millions)", y = ylab) +
    theme_paper + theme(legend.position = "bottom")
}

fk <- d |> filter(label %in% names(fk_lab))
pc <- d |> filter(label %in% names(pc_lab))
pa <- curve_panel(fk, fk_lab, fk_col, "apples_s", "apples eaten per episode",
                  "(a) Agents know the targeting: apples", c(0, 560), c(1, 0.42))
pb <- curve_panel(fk, fk_lab, fk_col, "alive_s", "share of episodes orchard alive",
                  "(b) Agents know the targeting: survival", c(0, 1))
pc1 <- curve_panel(pc, pc_lab, pc_col, "apples_s", "apples eaten per episode",
                   "(c) Public catches: apples", c(0, 560), c(1, 0.3))
pd <- curve_panel(pc, pc_lab, pc_col, "alive_s", "share of episodes orchard alive",
                  "(d) Public catches: survival", c(0, 1))

row1 <- (pa | pb) + plot_layout(guides = "collect") & theme(legend.position = "bottom", plot.background = element_rect(fill = paper, colour = NA))
row2 <- (pc1 | pd) + plot_layout(guides = "collect") & theme(legend.position = "bottom", plot.background = element_rect(fill = paper, colour = NA))
fig <- wrap_elements(row1) / wrap_elements(row2) & theme(plot.background = element_rect(fill = paper, colour = NA))
ggsave("paper/formulation/fig_curves_gg.pdf", fig, width = 9, height = 6.6, device = cairo_pdf)
ggsave("paper/formulation/fig_curves_gg.png", fig, width = 9, height = 6.6, dpi = 200, bg = paper,
       device = ragg::agg_png)
