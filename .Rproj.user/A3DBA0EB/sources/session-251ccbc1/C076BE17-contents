# ============================================================
#  TUGAS KELOMPOK - HIERARCHICAL CLUSTERING
#  Dataset : Wholesale Customers Dataset (Kaggle / UCI)
#  Metode  : Agglomerative Hierarchical Clustering
#  Evaluasi: Silhouette Coefficient
#  Tools   : R
# ============================================================
# Cara pakai:
#  1. Download dataset dari Kaggle:
#     https://www.kaggle.com/datasets/binovi/wholesale-customers-data-set
#  2. Simpan file CSV-nya di folder yang sama dengan script ini
#  3. Ganti nama file di baris 'read.csv(...)' jika perlu
#  4. Jalankan script ini di RStudio atau terminal R
# ============================================================


# ── 0. INSTALL & LOAD PACKAGE ────────────────────────────────────────────────
# Jalankan baris install.packages() hanya sekali jika belum terinstall

# install.packages("cluster")
# install.packages("ggplot2")
# install.packages("ggdendro")
# install.packages("factoextra")
# install.packages("dplyr")

library(cluster)      # silhouette(), agnes()
library(ggplot2)      # visualisasi
library(ggdendro)     # dendrogram ggplot2
library(factoextra)   # fviz_dend(), fviz_silhouette(), fviz_cluster()
library(dplyr)        # manipulasi data


# ── 1. LOAD DATASET ──────────────────────────────────────────────────────────
# Ganti nama file sesuai nama file CSV yang kamu download dari Kaggle
df_raw <- read.csv("Wholesale customers data.csv", stringsAsFactors = FALSE)

cat("==============================\n")
cat("  INFORMASI DATASET\n")
cat("==============================\n")
cat("Jumlah baris :", nrow(df_raw), "\n")
cat("Jumlah kolom :", ncol(df_raw), "\n\n")
cat("Nama kolom:\n")
print(names(df_raw))
cat("\nStruktur data:\n")
str(df_raw)
cat("\nRingkasan statistik:\n")
print(summary(df_raw))


# ── 2. PREPROCESSING ─────────────────────────────────────────────────────────

# 2a. Cek missing value
cat("\n==============================\n")
cat("  CEK MISSING VALUE\n")
cat("==============================\n")
cat("Total missing value per kolom:\n")
print(colSums(is.na(df_raw)))

# 2b. Hapus kolom non-numerik / kategorikal jika ada
#     Pada Wholesale Customers: kolom 'Channel' dan 'Region' adalah kategorikal
#     Kita drop keduanya, fokus ke fitur pengeluaran
df_numeric <- df_raw %>% select(-Channel, -Region)

cat("\nKolom yang digunakan untuk clustering:\n")
print(names(df_numeric))

# 2c. Normalisasi Min-Max (skala 0–1)
#     Penting karena satuan antar fitur berbeda (ribuan unit moneter)
normalize <- function(x) (x - min(x)) / (max(x) - min(x))
df_scaled  <- as.data.frame(lapply(df_numeric, normalize))

cat("\nContoh 5 baris data setelah normalisasi:\n")
print(head(df_scaled, 5))


# ── 3. HITUNG DISTANCE MATRIX ────────────────────────────────────────────────
# Menggunakan Euclidean Distance (sesuai jurnal referensi)
dist_matrix <- dist(df_scaled, method = "euclidean")

cat("\n==============================\n")
cat("  DISTANCE MATRIX\n")
cat("==============================\n")
cat("Dimensi distance matrix:", attr(dist_matrix, "Size"), "x",
    attr(dist_matrix, "Size"), "\n")


# ── 4. HIERARCHICAL CLUSTERING ───────────────────────────────────────────────
# Metode linkage: Ward.D2
# Ward.D2 meminimalkan total varians dalam cluster (paling umum dipakai)
hc <- hclust(dist_matrix, method = "ward.D2")

cat("\n==============================\n")
cat("  HIERARCHICAL CLUSTERING\n")
cat("==============================\n")
cat("Metode linkage : Ward.D2\n")
cat("Distance metric: Euclidean\n")
cat("Jumlah objek   :", length(hc$order), "\n")


# ── 5. EVALUASI SILHOUETTE COEFFICIENT (k = 2 s.d. 6) ───────────────────────
cat("\n==============================\n")
cat("  EVALUASI SILHOUETTE COEFFICIENT\n")
cat("==============================\n")

sil_values <- c()
k_range    <- 2:6

for (k in k_range) {
  cluster_labels <- cutree(hc, k = k)
  sil            <- silhouette(cluster_labels, dist_matrix)
  sil_mean       <- mean(sil[, 3])
  sil_values     <- c(sil_values, sil_mean)
  cat(sprintf("  k = %d  |  Mean Silhouette Coefficient = %.4f\n", k, sil_mean))
}

best_k   <- k_range[which.max(sil_values)]
best_sil <- max(sil_values)
cat(sprintf("\n>>> Cluster terbaik: k = %d (Silhouette = %.4f)\n", best_k, best_sil))


# ── 6. TERAPKAN CLUSTER TERBAIK ──────────────────────────────────────────────
df_raw$Cluster    <- as.factor(cutree(hc, k = best_k))
df_scaled$Cluster <- df_raw$Cluster

cat("\n==============================\n")
cat("  DISTRIBUSI CLUSTER\n")
cat("==============================\n")
print(table(df_raw$Cluster))

cat("\n==============================\n")
cat("  RATA-RATA TIAP CLUSTER (data asli)\n")
cat("==============================\n")
cluster_profile <- df_raw %>%
  group_by(Cluster) %>%
  summarise(across(names(df_numeric), mean)) %>%
  mutate(across(where(is.numeric), ~ round(., 1)))
print(as.data.frame(cluster_profile))


# ── 7. VISUALISASI ───────────────────────────────────────────────────────────

# ── 7a. DENDROGRAM ──────────────────────────────────────────────────────────
cat("\nMembuat Plot 1: Dendrogram...\n")

png("plot1_dendrogram.png", width = 1400, height = 700, res = 130)
fviz_dend(
  hc,
  k            = best_k,
  cex          = 0.5,
  main         = paste0("Dendrogram Hierarchical Clustering\n",
                        "(Ward.D2, Euclidean Distance, k = ", best_k, ")"),
  xlab         = "Observasi (Customer)",
  ylab         = "Height (Jarak)",
  sub          = "Wholesale Customers Dataset",
  color_labels_by_k = TRUE,
  rect         = TRUE,
  rect_fill    = TRUE,
  rect_border  = "jco",
  ggtheme      = theme_minimal()
)
dev.off()
cat("  -> Tersimpan: plot1_dendrogram.png\n")

# ── 7b. SILHOUETTE PLOT ─────────────────────────────────────────────────────
cat("Membuat Plot 2: Silhouette Plot...\n")

sil_obj <- silhouette(cutree(hc, k = best_k), dist_matrix)

png("plot2_silhouette.png", width = 1000, height = 700, res = 130)
fviz_silhouette(
  sil_obj,
  palette  = "jco",
  ggtheme  = theme_minimal(),
  main     = paste0("Silhouette Plot (k = ", best_k, ")\nWholesale Customers - Hierarchical Clustering")
)
dev.off()
cat("  -> Tersimpan: plot2_silhouette.png\n")

# ── 7c. SILHOUETTE BAR CHART (perbandingan k=2..6) ──────────────────────────
cat("Membuat Plot 3: Perbandingan Silhouette Coefficient...\n")

sil_df <- data.frame(
  k         = factor(k_range),
  Silhouette = round(sil_values, 4),
  Terbaik   = k_range == best_k
)

p3 <- ggplot(sil_df, aes(x = k, y = Silhouette, fill = Terbaik)) +
  geom_col(width = 0.55, color = "white") +
  geom_text(aes(label = sprintf("%.4f", Silhouette)),
            vjust = -0.5, size = 4, fontface = "bold") +
  scale_fill_manual(values = c("FALSE" = "#A0C4E8", "TRUE" = "#E15759"),
                    labels = c("Lainnya", "Terbaik"),
                    guide  = "none") +
  scale_y_continuous(limits = c(0, max(sil_values) + 0.15)) +
  annotate("text",
           x     = which(k_range == best_k),
           y     = best_sil + 0.10,
           label = paste0("Terbaik\nk = ", best_k),
           color = "#E15759", fontface = "bold", size = 3.8) +
  labs(
    title    = "Perbandingan Mean Silhouette Coefficient",
    subtitle = "Hierarchical Clustering (Ward.D2) — k = 2 hingga 6",
    x        = "Jumlah Cluster (k)",
    y        = "Mean Silhouette Coefficient"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title      = element_text(face = "bold", size = 14),
    plot.subtitle   = element_text(color = "gray40"),
    panel.grid.major.x = element_blank(),
    panel.grid.minor   = element_blank()
  )

ggsave("plot3_silhouette_comparison.png", p3, width = 8, height = 5, dpi = 130)
cat("  -> Tersimpan: plot3_silhouette_comparison.png\n")

# ── 7d. SCATTER PLOT CLUSTER (2 fitur terpilih) ─────────────────────────────
cat("Membuat Plot 4: Scatter Plot Cluster...\n")

p4 <- ggplot(
  data = cbind(df_numeric, Cluster = df_raw$Cluster),
  aes(x = Grocery, y = Milk, color = Cluster, shape = Cluster)
) +
  geom_point(size = 2.5, alpha = 0.8) +
  scale_color_brewer(palette = "Set1") +
  labs(
    title    = "Scatter Plot: Grocery vs Milk",
    subtitle = paste0("Hierarchical Clustering (k = ", best_k, ") — Wholesale Customers"),
    x        = "Grocery (unit)",
    y        = "Milk (unit)",
    color    = "Cluster",
    shape    = "Cluster"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title    = element_text(face = "bold"),
    plot.subtitle = element_text(color = "gray40"),
    panel.grid.minor = element_blank()
  )

ggsave("plot4_scatter_grocery_milk.png", p4, width = 9, height = 6, dpi = 130)
cat("  -> Tersimpan: plot4_scatter_grocery_milk.png\n")

# ── 7e. CLUSTER PROFILE BAR CHART ───────────────────────────────────────────
cat("Membuat Plot 5: Profil Cluster...\n")

profile_long <- tidyr::pivot_longer(
  cluster_profile,
  cols      = -Cluster,
  names_to  = "Fitur",
  values_to = "RataRata"
)

p5 <- ggplot(profile_long, aes(x = Fitur, y = RataRata, fill = Cluster)) +
  geom_col(position = "dodge", width = 0.65, color = "white") +
  geom_text(aes(label = round(RataRata, 0)),
            position = position_dodge(0.65),
            vjust = -0.4, size = 2.8) +
  scale_fill_brewer(palette = "Set1") +
  labs(
    title    = "Profil Rata-Rata Setiap Cluster",
    subtitle = paste0("Hierarchical Clustering (k = ", best_k, ") — Wholesale Customers"),
    x        = "",
    y        = "Rata-Rata (unit)",
    fill     = "Cluster"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title       = element_text(face = "bold"),
    plot.subtitle    = element_text(color = "gray40"),
    axis.text.x      = element_text(angle = 20, hjust = 1),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank()
  )

ggsave("plot5_cluster_profile.png", p5, width = 10, height = 6, dpi = 130)
cat("  -> Tersimpan: plot5_cluster_profile.png\n")


# ── 8. SIMPAN HASIL CLUSTERING KE CSV ────────────────────────────────────────
write.csv(df_raw, "hasil_clustering.csv", row.names = FALSE)
cat("\nHasil clustering tersimpan: hasil_clustering.csv\n")


# ── 9. RINGKASAN AKHIR ───────────────────────────────────────────────────────
cat("\n")
cat("============================================================\n")
cat("  RINGKASAN HASIL HIERARCHICAL CLUSTERING\n")
cat("============================================================\n")
cat("Dataset          : Wholesale Customers (Kaggle/UCI)\n")
cat("Jumlah data      :", nrow(df_raw), "baris\n")
cat("Fitur clustering :", paste(names(df_numeric), collapse = ", "), "\n")
cat("Metode linkage   : Ward.D2\n")
cat("Distance metric  : Euclidean\n")
cat("Normalisasi      : Min-Max (0-1)\n")
cat(sprintf("Cluster terbaik  : k = %d\n", best_k))
cat(sprintf("Silhouette score : %.4f\n", best_sil))
cat("------------------------------------------------------------\n")
cat("File output:\n")
cat("  - plot1_dendrogram.png\n")
cat("  - plot2_silhouette.png\n")
cat("  - plot3_silhouette_comparison.png\n")
cat("  - plot4_scatter_grocery_milk.png\n")
cat("  - plot5_cluster_profile.png\n")
cat("  - hasil_clustering.csv\n")
cat("============================================================\n")