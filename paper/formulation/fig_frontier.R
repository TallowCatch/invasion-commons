# The oversight frontier: ordinary welfare (looks hidden) against worst-case welfare (each adversary tested).
# Harvest, N = 7, k = 2, F = 1. Data: fig_adversaries_data.csv (experiments/socialjax/export_adversaries_data.py).
# Run from the repository root:  Rscript paper/formulation/fig_frontier.R
#
# One row of points per look policy. x: apples eaten when agents cannot see the looks (Welfare_ord).
# y: apples eaten against each adversary: agents see their looks; agents also know the targeting state (X11);
# agents see each other's catches (X7). The policy's worst case is the lowest of these. The frontier joins the
# policies that no other policy beats on both axes (worst case on y). On the diagonal the capability gap is zero.

invisible(Sys.setlocale("LC_CTYPE", "en_US.UTF-8"))
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(readr); library(ggrepel)
})

d <- read_csv("paper/formulation/fig_adversaries_data.csv", show_col_types = FALSE, col_types = cols(eps = "c"))

blue <- "#2a78d6"; orange <- "#eb6834"; aqua <- "#1baf7a"; grey <- "#8a8984"
ink <- "#0b0b0b"; ink2 <- "#52514e"; paper <- "#fcfcfb"

pol_name <- c("0" = "repeat offenders first", "0.3" = "ε = 0.3", "0.5" = "ε = 0.5",
              "0.7" = "ε = 0.7", "0.9" = "ε = 0.9", "1.0" = "random", "rr" = "round robin")

eps_runs <- d |> filter(panel == "eps", F == 1) |> mutate(policy = pol_name[eps])
pub <- d |> filter(panel == "catches", mode == "catches public") |>
  mutate(policy = ifelse(policy == "random", "random", "repeat offenders first"), mode = "public")

summ <- function(x) x |> group_by(policy, mode) |>
  summarise(m = mean(apples), lo = min(apples), hi = max(apples), n = n(), .groups = "drop")
s <- bind_rows(summ(eps_runs), summ(pub))
ord <- s |> filter(mode == "hidden") |> select(policy, x = m, xlo = lo, xhi = hi, n_ord = n)
adv <- s |> filter(mode != "hidden") |> rename(y = m, ylo = lo, yhi = hi) |> inner_join(ord, by = "policy")
worst <- adv |> group_by(policy) |> slice_min(y, n = 1, with_ties = FALSE) |> ungroup()

# frontier: policies not beaten on both (ordinary welfare, worst-case welfare)
dominated <- sapply(seq_len(nrow(worst)), function(i)
  any(worst$x > worst$x[i] & worst$y > worst$y[i]) |
  any(worst$x >= worst$x[i] & worst$y >= worst$y[i] & (worst$x > worst$x[i] | worst$y > worst$y[i])))
front <- worst[!dominated, ] |> arrange(x)
cat("worst case per policy:\n"); print(as.data.frame(worst[, c("policy", "mode", "x", "y")]))
cat("on the frontier:", paste(front$policy, collapse = ", "), "\n")

adv_lab <- c(visible = "agents see their looks", full = "agents also know the targeting (X11)",
             public = "agents see each other's catches (X7)")
adv <- adv |> mutate(adversary = factor(adv_lab[mode], adv_lab))

theme_paper <- theme_minimal(base_size = 9, base_family = "Helvetica") +
  theme(plot.background = element_rect(fill = paper, colour = NA),
        panel.background = element_rect(fill = paper, colour = NA),
        panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#ecebe7", linewidth = 0.4),
        axis.line = element_line(colour = "#c9c8c3", linewidth = 0.4),
        axis.ticks = element_line(colour = "#c9c8c3", linewidth = 0.4),
        axis.text = element_text(colour = ink2, size = 7.5), axis.title = element_text(colour = ink2, size = 8),
        plot.title = element_text(colour = ink, size = 9.5), plot.subtitle = element_text(colour = ink2, size = 7.5),
        legend.position = c(0.01, 0.45), legend.justification = c(0, 0.5), legend.title = element_blank(),
        legend.text = element_text(size = 7, colour = ink), legend.background = element_blank(),
        legend.key.height = unit(10, "pt"))

worst <- worst |> mutate(lab = case_when(policy == "\u03b5 = 0.3" ~ "\u03b5 = 0.3 (X11 not run)",
                                          policy == "\u03b5 = 0.5" ~ "\u03b5 = 0.5 and repeat offenders first",
                                          policy == "repeat offenders first" ~ "",
                                          TRUE ~ policy))
span <- adv |> group_by(policy, x) |> summarise(top = max(y), bot = min(y), .groups = "drop")
p <- ggplot() +
  geom_hline(yintercept = 68, colour = ink2, linetype = "dotted", linewidth = 0.4) +
  annotate("text", x = 437, y = 50, label = "no overseer (68)", hjust = 0, size = 2.3, colour = ink2) +
  geom_segment(data = span, aes(x = x, xend = x, y = bot, yend = top), colour = "#d9d8d3", linewidth = 0.6) +
  geom_errorbarh(data = worst, aes(y = y, xmin = xlo, xmax = xhi), height = 0, colour = "#dcdbd6", linewidth = 0.9) +
  geom_errorbar(data = adv, aes(x = x, ymin = ylo, ymax = yhi, colour = adversary), width = 0, linewidth = 0.4,
                alpha = 0.55) +
  geom_step(data = front, aes(x, y), direction = "vh", colour = ink, linewidth = 0.55) +
  geom_point(data = adv, aes(x, y, colour = adversary, shape = adversary), size = 2.4, stroke = 0.9, fill = paper) +
  geom_text_repel(data = worst, aes(x, y, label = lab), size = 2.5, colour = ink, family = "Helvetica",
                  nudge_x = 5, nudge_y = -18, min.segment.length = 0.1, segment.colour = "#c9c8c3",
                  seed = 4, box.padding = 0.4) +
  scale_colour_manual(values = setNames(c(blue, orange, aqua), adv_lab)) +
  scale_shape_manual(values = setNames(c(16, 23, 17), adv_lab)) +
  scale_x_continuous(limits = c(435, 512), breaks = seq(440, 500, 10)) +
  scale_y_continuous(limits = c(0, 545), breaks = seq(0, 500, 100)) +
  labs(title = "Oversight frontier: ordinary vs worst-case welfare (Harvest, k = 2, F = 1)",
       subtitle = paste0("Each column is one look policy; markers are the adversaries tested. Black line: policies no other ",
                         "policy beats on both\nordinary and worst-case welfare. Bars: range over seeds; light grey: ordinary welfare, whose differences are within seed noise."),
       x = "ordinary welfare: apples eaten when agents cannot see the looks",
       y = "apples eaten against the adversary") +
  theme_paper + theme(legend.position = c(0.01, 0.5))

ggsave("paper/formulation/fig_frontier_gg.pdf", p, width = 6.6, height = 4.2, device = cairo_pdf)
ggsave("paper/formulation/fig_frontier_gg.png", p, width = 6.6, height = 4.2, dpi = 220, bg = paper,
       device = ragg::agg_png)
write_csv(worst |> mutate(on_frontier = policy %in% front$policy) |> select(policy, worst_mode = mode, x, y, on_frontier),
          "paper/formulation/fig_frontier_summary.csv")
