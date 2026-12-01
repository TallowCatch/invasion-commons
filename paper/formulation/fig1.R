# Figure 1 of the formulation note: six results panels, journal style (theme_paper.R).
# Data: fig1_cost_data.csv (experiments/socialjax/export_fig1_cost_data.py), one row per training run,
# end-of-training values (mean over the last 10% of PPO updates).
# Markers / bars: mean over runs; error bars: range over runs (min to max); open circles: single runs.
# Run from the repository root:  Rscript paper/formulation/fig1.R

source("paper/formulation/theme_paper.R")
suppressPackageStartupMessages(library(ggrepel))
d <- read_csv("paper/formulation/fig1_cost_data.csv", show_col_types = FALSE, col_types = cols(x = "c", label = "c")) |>
  filter(fig == "fig1")
none_harvest <- 68
summ <- function(x, ...) x |> group_by(...) |>
  summarise(lo = min(v), hi = max(v), m = mean(v), n = n(), .groups = "drop")
bar_panel <- function(dd, metric, fills, ylim, ybreaks, ylab, title) {
  dd <- dd |> mutate(v = .data[[metric]], x = reorder(x, order))
  m <- summ(dd, x)
  ggplot(dd, aes(x, v)) +
    geom_col(data = m, aes(y = m, fill = x), width = 0.68, colour = "black", linewidth = 0.5, show.legend = FALSE) +
    geom_errorbar(data = m, aes(y = m, ymin = lo, ymax = hi), width = 0.2, linewidth = 0.5) +
    geom_point(position = position_jitter(width = 0.1, height = 0, seed = 1), shape = 21, size = 1.3,
               fill = "white", stroke = 0.4) +
    scale_fill_manual(values = fills) +
    scale_y_continuous(limits = ylim, breaks = ybreaks, expand = c(0, 0)) +
    labs(title = title, x = NULL, y = ylab) + theme_paper()
}

# (a) share of random looks
a <- d |> filter(panel == "a") |> mutate(x = as.numeric(x), v = apples)
ser <- c("looks hidden, F = 1", "looks visible, F = 1", "looks visible, F = 2", "know targeting, F = 1",
         "know targeting, F = 2")
am <- summ(a, series, x) |> mutate(series = factor(series, ser))
pa <- ggplot(am, aes(x, m, group = series)) +
  geom_hline(yintercept = none_harvest, linetype = "dotted", linewidth = 0.45) +
  geom_line(aes(colour = series, linetype = series), linewidth = 0.7) +
  geom_errorbar(aes(ymin = lo, ymax = hi, colour = series), width = 0.025, linewidth = 0.45) +
  geom_point(aes(fill = series, shape = series), size = 2.3, stroke = 0.45) +
  annotate("text", x = 0.02, y = none_harvest - 30, label = "no overseer", hjust = 0, size = 2.4, family = FONT) +
  scale_colour_manual(values = setNames(c(pal$grey, pal$blue, pal$orange, pal$blue, pal$orange), ser)) +
  scale_fill_manual(values = setNames(c(pal$grey, pal$blue, pal$orange, pal$blue, pal$orange), ser)) +
  scale_shape_manual(values = setNames(c(22, 21, 21, 23, 23), ser)) +
  scale_linetype_manual(values = setNames(c("solid", "solid", "solid", "22", "22"), ser)) +
  scale_x_continuous(breaks = c(0, 0.3, 0.5, 0.7, 0.9, 1), expand = expansion(add = 0.04)) +
  scale_y_continuous(limits = c(0, 600), breaks = seq(0, 600, 100), expand = c(0, 0)) +
  guides(colour = guide_legend(ncol = 2), fill = guide_legend(ncol = 2), shape = guide_legend(ncol = 2),
         linetype = guide_legend(ncol = 2)) +
  labs(title = "(a) Visible looks must be random", x = "Share of looks that are random, ε",
       y = "Apples eaten per episode") +
  theme_paper() + theme(legend.position = "top", legend.justification = c(0, 1),
                        legend.text = element_text(size = 6.6), legend.key.width = unit(13, "pt"),
                        legend.spacing.x = unit(2, "pt"), legend.margin = margin(0, 0, -6, 0))

# (b) predictable looks that agents see, three sanction sizes
b <- d |> filter(panel == "b")
rnd <- mean(b$apples[b$series == "random reference"])
pb <- bar_panel(b |> filter(series != "random reference"), "apples", rep(pal$blue, 3), c(0, 600),
                seq(0, 600, 100), "Apples eaten per episode", "(b) Predictable looks, agents see them") +
  geom_hline(yintercept = rnd, colour = pal$aqua, linewidth = 0.8) +
  geom_hline(yintercept = none_harvest, linetype = "dotted", linewidth = 0.45) +
  annotate("text", x = 3.4, y = rnd + 25, label = sprintf("random looks, F = 1: %.0f", rnd), hjust = 1, size = 2.4,
           family = FONT)

# (c) judges: survival against the sanction a harmful violation meets
cc <- d |> filter(panel == "c") |> mutate(x = as.numeric(x), v = alive)
cm <- summ(cc, series, label, x)
fam <- c("Qwen2.5 judges (3B-72B)", "gpt-oss-20B variants", "perfect judge")
cm <- cm |> mutate(series = factor(series, fam),
                   tag = case_when(label == "Qwen 3B" & x < 0.2 ~ "3B", label == "Qwen 7B" & x < 1 ~ "7B",
                                   label == "inverted" & x < 0.6 ~ "inverted", label == "coin flip" & x < 0.8 ~ "coin flip",
                                   label == "Qwen 14B" & x < 1 ~ "14B–72B", TRUE ~ ""))
pc <- ggplot(cm, aes(x, m)) +
  annotate("rect", xmin = 0.91, xmax = 0.97, ymin = -Inf, ymax = Inf, fill = pal$light) +
  annotate("text", x = 0.875, y = 0.5, label = "ρ* band", size = 2.4, family = FONT, angle = 90) +
  geom_errorbar(aes(ymin = lo, ymax = hi, colour = series), width = 0.035, linewidth = 0.45) +
  geom_point(aes(fill = series, shape = series), size = 2.3, stroke = 0.45) +
  geom_text_repel(aes(label = tag), size = 2.3, family = FONT, min.segment.length = 0.2, segment.size = 0.3,
                  segment.colour = "#9a9994", box.padding = 0.35, seed = 2, nudge_y = 0.1) +
  scale_colour_manual(values = setNames(c(pal$blue, pal$orange, pal$aqua), fam)) +
  scale_fill_manual(values = setNames(c(pal$blue, pal$orange, pal$aqua), fam)) +
  scale_shape_manual(values = setNames(c(21, 23, 22), fam)) +
  scale_y_continuous(limits = c(-0.05, 1.03), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
  scale_x_continuous(limits = c(0, 2.1), breaks = seq(0, 2, 0.5), expand = c(0, 0)) +
  labs(title = "(c) Judges: only harmful-case misses count", x = "Sanction a harmful violation meets, ρₕ",
       y = "Share of time orchard alive") +
  theme_paper() + theme(legend.position = c(0.98, 0.45), legend.justification = c(1, 0.5))

# (d) Clean Up, (e) regional overseers
pd <- bar_panel(d |> filter(panel == "d"), "alive", c(pal$grey, pal$blue, pal$blue, pal$aqua), c(0, 1.0001),
                seq(0, 1, 0.25), "Share of time orchard alive", "(d) Clean Up: enforcement cannot create cleaning") +
  theme(axis.text.x = element_text(size = 7))
pe <- bar_panel(d |> filter(panel == "e"), "apples", c(pal$grey, pal$blue, pal$blue, pal$aqua), c(0, 600),
                seq(0, 600, 100), "Apples eaten per episode", "(e) Regional budgets must follow headcount") +
  theme(axis.text.x = element_text(size = 7))

# (f) spread at equal rho
f <- d |> filter(panel == "f") |> mutate(x = reorder(x, order), v = apples)
fm <- summ(f, series, x)
dg <- position_dodge(width = 0.35)
pf <- ggplot(fm, aes(x, m, group = series)) +
  geom_point(data = f, aes(x, v, colour = series), position = position_jitterdodge(jitter.width = 0.06,
             dodge.width = 0.35, seed = 1), shape = 1, size = 1.1, stroke = 0.4, show.legend = FALSE) +
  geom_errorbar(aes(ymin = lo, ymax = hi, colour = series), position = dg, width = 0.1, linewidth = 0.5) +
  geom_point(aes(fill = series, shape = series), position = dg, size = 2.6, stroke = 0.45) +
  scale_colour_manual(values = c("trained 1e8 steps" = pal$blue, "trained 3e8 steps" = pal$orange)) +
  scale_fill_manual(values = c("trained 1e8 steps" = pal$blue, "trained 3e8 steps" = pal$orange)) +
  scale_shape_manual(values = c("trained 1e8 steps" = 21, "trained 3e8 steps" = 23)) +
  scale_y_continuous(limits = c(380, 540), breaks = seq(380, 540, 40), expand = c(0, 0)) +
  labs(title = "(f) Same ρ: rare big sanctions cost welfare", x = NULL, y = "Apples eaten per episode") +
  theme_paper() + theme(legend.position = c(0.02, 1), legend.justification = c(0, 1))

fig <- (pa | pb | pc) / (pd | pe | pf)
save_fig(fig, "fig_results_gg", 11.5, 7.4)
