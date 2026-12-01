# Blind-spot figure: agents put their violations where the judge cannot see them.
# Three judges miss the same share of violations on average (21.5%) but in different situations.
# Harvest, N = 7, k = 7 looks per step, 5 runs per judge and sanction level.
# Data: fig_blindspot_judges.csv, fig_blindspot_runs.csv (experiments/socialjax/export_blindspot_data.py).
# Run from the repository root:  Rscript paper/formulation/fig_blindspot.R

source("paper/formulation/theme_paper.R")
J <- read_csv("paper/formulation/fig_blindspot_judges.csv", show_col_types = FALSE)
R <- read_csv("paper/formulation/fig_blindspot_runs.csv", show_col_types = FALSE)
jud <- c("gpt-oss-20B (real)", "coin flip", "inverted gpt-oss")
sit <- c("0 nearby\n(harmful)", "1 nearby", "2 nearby\n(mild)")

# (a) the rule, drawn: the agent eats the apple it stands on; what matters is how many apples are left within
# 2 steps (the 12 cells around it). Fewer than 3 is a violation; 0 means the patch cannot grow back.
cells <- expand.grid(x = -2:2, y = -2:2) |> mutate(near = abs(x) + abs(y) <= 2 & !(x == 0 & y == 0))
spots <- list(c(-1, 1), c(1, -1))
scene <- function(n, title) {
  ap <- if (n > 0) do.call(rbind, lapply(spots[seq_len(n)], function(p) data.frame(x = p[1], y = p[2]))) else
    data.frame(x = numeric(0), y = numeric(0))
  cells |> mutate(scene = title) |> list(apples = ap |> mutate(scene = title))
}
scenes <- c("Mild: 2 left nearby", "1 left nearby", "Harmful: 0 left")
sc <- lapply(seq_along(scenes), function(i) scene(c(2, 1, 0)[i], scenes[i]))
grid_df <- bind_rows(lapply(sc, `[[`, 1)) |> mutate(scene = factor(scene, scenes))
apple_df <- bind_rows(lapply(sc, `[[`, 2)) |> mutate(scene = factor(scene, scenes))
agent_df <- data.frame(x = 0, y = 0, scene = factor(scenes, scenes))
pa <- ggplot() +
  geom_tile(data = grid_df, aes(x, y, fill = near), colour = "white", linewidth = 0.8, width = 0.96, height = 0.96) +
  geom_point(data = apple_df, aes(x, y), shape = 21, size = 4.2, fill = pal$aqua, colour = "black", stroke = 0.45) +
  geom_point(data = agent_df, aes(x, y), shape = 21, size = 5.4, fill = pal$blue, colour = "black", stroke = 0.5) +
  facet_wrap(~scene, nrow = 1) +
  scale_fill_manual(values = c(`TRUE` = "#d6d5cf", `FALSE` = "#f4f4f2"), guide = "none") +
  coord_equal() +
  labs(title = "(a) The rule",
       subtitle = paste0("An agent (blue) eats the apple it stands on. Count the apples (green) left within two steps ",
                         "(shaded).\nFewer than 3 is a violation. With none left, that patch can never grow back: the harmful case.")) +
  theme_void(base_family = FONT) +
  theme(plot.title = element_text(face = "bold", size = 9.5), plot.subtitle = element_text(size = 8, colour = pal$ink2),
        strip.text = element_text(face = "bold", size = 8.5, margin = margin(b = 3)),
        plot.background = element_rect(fill = "white", colour = NA), plot.margin = margin(4, 4, 8, 4))

# (b) where each judge is blind
jb <- J |> mutate(judge = factor(judge, rev(jud)), sit = factor(sit[near + 1], sit))
heat <- function(df, val, hi, title, legend) {
  ggplot(df, aes(sit, judge, fill = .data[[val]])) +
    geom_tile(colour = "white", linewidth = 1.2) +
    geom_text(aes(label = sprintf("%.0f%%", 100 * .data[[val]]),
                  colour = .data[[val]] > 0.45), size = 3, family = FONT, fontface = "bold", show.legend = FALSE) +
    scale_fill_gradient(low = "#f6f6f4", high = hi, limits = c(0, 1), name = legend,
                        labels = function(x) paste0(100 * x, "%")) +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "black")) +
    scale_x_discrete(position = "bottom", expand = c(0, 0)) + scale_y_discrete(expand = c(0, 0)) +
    labs(title = title, x = NULL, y = NULL) +
    theme_paper() + theme(axis.line = element_blank(), axis.ticks = element_blank(),
                          legend.position = "bottom", legend.title = element_text(size = 7.5),
                          legend.key.width = unit(26, "pt"), legend.key.height = unit(7, "pt"),
                          plot.margin = margin(5, 12, 5, 5)) +
    guides(fill = guide_colourbar(title.position = "top", title.hjust = 0.5))
}
pb <- heat(jb, "miss", pal$blue, "(b) Where each judge is blind", "share of violations missed") +
  labs(subtitle = "gpt-oss fitted from 2,463 real verdicts; the other two\nbuilt to miss the same 22% of violations on average")

# (c) where trained agents break the rule (c = 2: all survive, so the difference is where they violate)
rc <- R |> filter(c == 2) |> group_by(judge) |>
  summarise(across(starts_with("share_near"), mean), .groups = "drop") |>
  tidyr::pivot_longer(starts_with("share_near"), names_to = "near", values_to = "share") |>
  mutate(near = as.integer(sub("share_near", "", near)), sit = factor(sit[near + 1], sit),
         judge = factor(judge, rev(jud)))
pc <- heat(rc, "share", pal$orange, "(c) Where trained agents break the rule", "share of their violations") +
  labs(subtitle = "Sanction level c = 2, mean of 5 runs.\nCoin flip row: where agents go when the judge is even") +
  theme(axis.text.y = element_blank())

# (d) what it costs: orchard survival at the lower sanction level
rd <- R |> filter(c == 1) |> mutate(judge = factor(judge, rev(jud)))
rdm <- rd |> group_by(judge) |> summarise(lo = min(alive), hi = max(alive), m = mean(alive),
                                          apples = mean(apples), .groups = "drop")
pd <- ggplot(rdm, aes(m, judge)) +
  geom_col(aes(fill = judge), width = 0.6, colour = "black", linewidth = 0.5, show.legend = FALSE) +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.18, linewidth = 0.5) +
  geom_point(data = rd, aes(alive, judge), position = position_jitter(height = 0.12, width = 0, seed = 1),
             shape = 21, fill = "white", size = 1.3, stroke = 0.4) +
  geom_text(aes(x = pmax(m, 0) + 0.04, label = sprintf("%.0f apples", apples)), hjust = 0, size = 2.6,
            family = FONT) +
  scale_fill_manual(values = setNames(c(pal$aqua, pal$grey, pal$orange), jud)) +
  scale_x_continuous(limits = c(0, 1.45), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
  labs(title = "(d) What it costs", subtitle = "Sanction level c = 1, 5 runs.\nOnly the judge blind to mild cases keeps the orchard", x = "Share of time orchard alive", y = NULL) +
  theme_paper() + theme(axis.text.y = element_blank())

bottom <- (pb | pc | pd) + plot_layout(widths = c(1, 1, 1))
fig <- wrap_elements(pa) / bottom + plot_layout(heights = c(0.8, 1))
save_fig(fig, "fig_blindspot_gg", 10.5, 6.6)
