# Stronger adversaries (X11 full knowledge, X7 public catches) in ggplot2.
# Data: fig_adversaries_data.csv (experiments/socialjax/export_adversaries_data.py), one row per training run.
# Run from the repository root:  Rscript paper/formulation/fig_adversaries.R

invisible(Sys.setlocale("LC_CTYPE", "en_US.UTF-8"))  # Greek letters (epsilon, rho) need UTF-8
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(readr); library(patchwork)
})

d <- read_csv("paper/formulation/fig_adversaries_data.csv", show_col_types = FALSE)

blue <- "#2a78d6"; orange <- "#eb6834"; aqua <- "#1baf7a"; grey <- "#8a8984"
ink <- "#0b0b0b"; ink2 <- "#52514e"; paper <- "#fcfcfb"; none_harvest <- 68

mode_lab <- c(hidden = "looks hidden", visible = "agents see their looks",
              full = "agents also know the targeting")
mode_col <- setNames(c(grey, blue, orange), mode_lab)
mode_shape <- setNames(c(15, 16, 23), mode_lab)
mode_lty <- setNames(c("solid", "solid", "22"), mode_lab)

theme_paper <- theme_minimal(base_size = 9, base_family = "Helvetica") +
  theme(plot.background = element_rect(fill = paper, colour = NA),
        panel.background = element_rect(fill = paper, colour = NA),
        panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(),
        panel.grid.major.y = element_line(colour = "#ecebe7", linewidth = 0.4),
        axis.line = element_line(colour = "#c9c8c3", linewidth = 0.4),
        axis.ticks = element_line(colour = "#c9c8c3", linewidth = 0.4),
        axis.text = element_text(colour = ink2, size = 7.5),
        axis.title = element_text(colour = ink2, size = 8),
        plot.title = element_text(colour = ink, size = 9.5, hjust = 0),
        legend.position = c(0.02, 1), legend.justification = c(0, 1),
        legend.title = element_blank(), legend.text = element_text(size = 7, colour = ink),
        legend.key.width = unit(14, "pt"), legend.key.height = unit(9, "pt"),
        legend.background = element_blank())

eps_panel <- function(f, title) {
  e <- d |> filter(panel == "eps", F == f) |> mutate(eps = as.numeric(eps), mode = factor(mode_lab[mode], mode_lab))
  m <- e |> group_by(mode, eps) |> summarise(apples = mean(apples), .groups = "drop")
  ggplot(e, aes(eps, apples, colour = mode, shape = mode, linetype = mode)) +
    geom_hline(yintercept = none_harvest, colour = ink2, linetype = "dotted", linewidth = 0.4) +
    geom_point(position = position_jitter(width = 0.012, height = 0, seed = 1), size = 1, alpha = 0.45,
               shape = 16, show.legend = FALSE) +
    geom_line(data = m, linewidth = 0.8) +
    geom_point(data = m, size = 2.4, fill = paper, stroke = 0.9) +
    annotate("text", x = 0.02, y = none_harvest - 30, label = "no overseer", hjust = 0, size = 2.4, colour = ink2, family = "Helvetica") +
    scale_colour_manual(values = mode_col) + scale_shape_manual(values = mode_shape) +
    scale_linetype_manual(values = mode_lty) +
    scale_x_continuous(breaks = sort(unique(e$eps))) +
    scale_y_continuous(limits = c(0, 700), breaks = seq(0, 500, 100)) +
    labs(title = title, x = "share of looks that are random, ε", y = "apples eaten per episode") +
    theme_paper
}

pa <- eps_panel(1, "(a) Sanction F = 1")
pb <- eps_panel(2, "(b) Sanction F = 2") + labs(y = NULL)

# (c) public catches
cdat <- d |> filter(panel == "catches") |>
  mutate(policy = factor(policy, c("repeat offenders first", "random")),
         mode = factor(mode, c("catches private", "catches public")))
cm <- cdat |> group_by(policy, mode) |> summarise(top = max(apples), apples = mean(apples), .groups = "drop")
dodge <- position_dodge(width = 0.8)
pc <- ggplot(cdat, aes(policy, apples, fill = mode)) +
  geom_col(data = cm, position = dodge, width = 0.74, colour = paper, linewidth = 0.8) +
  geom_point(position = position_jitterdodge(jitter.width = 0.12, dodge.width = 0.8, seed = 1),
             size = 1, alpha = 0.6, colour = ink, show.legend = FALSE) +
  geom_text(data = cm, aes(y = top + 22, label = round(apples)), position = dodge, size = 2.6, colour = ink) +
  annotate("text", x = c(1, 2), y = 600, label = c("p = 0.018", "p = 0.57"), size = 2.4, colour = ink2) +
  scale_fill_manual(values = c("catches private" = grey, "catches public" = aqua)) +
  scale_x_discrete(labels = c("repeat offenders\nfirst", "random")) +
  scale_y_continuous(limits = c(0, 700), breaks = seq(0, 500, 100)) +
  labs(title = "(c) Public catches (X7)", x = NULL, y = "apples eaten per episode") +
  theme_paper + theme(legend.position = c(0.55, 1))

# (d) survival against the sanction actually met (full-knowledge arms; post hoc)
f <- d |> filter(panel == "eps", mode == "full", eps > 0) |>
  mutate(eps = as.numeric(eps), Fl = factor(paste("F =", F)))
fm <- f |> group_by(Fl, F, eps) |> summarise(rho = mean(rho_eff), alive = mean(alive), .groups = "drop") |>
  mutate(lab = case_when(F == 1 & eps == 0.9 ~ "", F == 1 & eps == 1 ~ "ε = 0.9, 1",
                         TRUE ~ paste("ε =", eps)),
         nx = case_when(F == 1 & eps == 1 ~ -0.06, F == 1 & eps == 0.7 ~ 0.13, F == 2 & eps == 0.3 ~ 0.12,
                         F == 1 & eps == 0.5 ~ 0.06,
                        TRUE ~ 0),
         ny = case_when(F == 1 & eps == 1 ~ -0.07, F == 1 & eps == 0.7 ~ 0, F == 2 & eps == 0.3 ~ -0.02,
                        TRUE ~ 0.08))
pd <- ggplot(f, aes(rho_eff, alive, colour = Fl, shape = Fl)) +
  annotate("rect", xmin = 0.91, xmax = 0.97, ymin = -Inf, ymax = Inf, fill = "#ecebe7") +
  annotate("text", x = 0.94, y = 1.2, label = "ρ* band\n(judges, X5)", size = 2.2, colour = ink2,
           lineheight = 0.9) +
  geom_point(size = 1, alpha = 0.45, shape = 16, show.legend = FALSE) +
  geom_point(data = fm, aes(rho, alive), size = 2.6, fill = paper, stroke = 0.9) +
  geom_text(data = fm, aes(rho + nx, alive + ny, label = lab), size = 2.3, colour = ink2, show.legend = FALSE) +
  scale_colour_manual(values = c("F = 1" = blue, "F = 2" = orange)) +
  scale_shape_manual(values = c("F = 1" = 16, "F = 2" = 23)) +
  scale_y_continuous(limits = c(-0.08, 1.3), breaks = seq(0, 1, 0.25)) +
  labs(title = "Post hoc: survival against the sanction violators met (X11)",
       x = "sanction violators actually met: F \u00d7 share caught / (2/7)",
       y = "share of time orchard alive") +
  theme_paper + theme(legend.position = c(0.75, 0.6))

# Main figure: (a)-(c). Panel (d) is post hoc (its x-axis is produced by the behaviour it explains): appendix only.
fig <- (pa | pb | pc) + plot_layout(widths = c(1.25, 0.9, 1)) &
  theme(plot.background = element_rect(fill = paper, colour = NA))
ggsave("paper/formulation/fig_adversaries_gg.pdf", fig, width = 10, height = 3.6, device = cairo_pdf)
ggsave("paper/formulation/fig_adversaries_gg.png", fig, width = 10, height = 3.6, dpi = 200, bg = paper,
       device = ragg::agg_png)
pd <- pd + labs(subtitle = paste0("Full-knowledge arms; the x-axis is measured from the same runs, so this is a reading, ",
                                  "not a test.\nBig markers: mean; dots: single runs.")) +
  theme(plot.subtitle = element_text(colour = ink2, size = 7))
ggsave("paper/formulation/fig_posthoc_gg.pdf", pd, width = 5, height = 3.6, device = cairo_pdf)
ggsave("paper/formulation/fig_posthoc_gg.png", pd, width = 5, height = 3.6, dpi = 200, bg = paper,
       device = ragg::agg_png)
