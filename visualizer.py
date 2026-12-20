import numpy as np
import matplotlib.pyplot as plt


class Visualizer:
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name
        self.prefix = dataset_name.lower().replace(" ", "_")

    # Plot target class counts
    def plot_class_distribution(self, y_labels):
        unique, counts = np.unique(y_labels, return_counts=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(unique, counts, color="#4C78A8")
        ax.set_title(f"{self.dataset_name} - Class Distribution")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        fig.savefig(f"{self.prefix}_class_distribution.png", dpi=150)
        plt.close(fig)

    # Plot correlation heatmap for top varying numeric features
    def plot_correlation_heatmap(self, X_num_df, max_features=12):
        if X_num_df.empty:
            return
        df_clean = X_num_df.replace([np.inf, -np.inf], np.nan).fillna(X_num_df.median(numeric_only=True))
        top_cols = df_clean.var().sort_values(ascending=False).head(max_features).index
        corr = df_clean[top_cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(top_cols)))
        ax.set_yticks(range(len(top_cols)))
        ax.set_xticklabels(top_cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(top_cols, fontsize=8)
        ax.set_title(f"{self.dataset_name} - Top Feature Correlations")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        fig.savefig(f"{self.prefix}_correlation_heatmap.png", dpi=150)
        plt.close(fig)

    # Plot distribution of the highest-variance numeric features by class
    def plot_feature_distribution(self, X_num_df, y_labels, max_features=2):
        if X_num_df.empty:
            return
        df_clean = X_num_df.replace([np.inf, -np.inf], np.nan)
        top_cols = df_clean.var().sort_values(ascending=False).head(max_features).index.tolist()
        classes = np.unique(y_labels)
        fig, axes = plt.subplots(1, len(top_cols), figsize=(6 * len(top_cols), 4))
        if len(top_cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, top_cols):
            for cls in classes:
                vals = df_clean.loc[np.array(y_labels) == cls, col].dropna()
                if len(vals) > 0:
                    low, high = np.percentile(vals, [1, 99])
                    vals = vals[(vals >= low) & (vals <= high)]
                    ax.hist(vals, bins=25, alpha=0.5, label=str(cls))
            ax.set_title(f"{col} by Class")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
            ax.legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(f"{self.prefix}_feature_distribution.png", dpi=150)
        plt.close(fig)

    # Plot confusion matrices for all evaluated models
    def plot_confusion_matrices(self, conf_matrices, class_names):
        n = len(conf_matrices)
        cols = 3
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
        axes = np.array(axes).reshape(-1)
        for ax, (name, cm) in zip(axes, conf_matrices.items()):
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(name, fontsize=9)
            ax.set_xticks(range(len(class_names)))
            ax.set_yticks(range(len(class_names)))
            ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=7)
            ax.set_yticklabels(class_names, fontsize=7)
            ax.set_xlabel("Predicted", fontsize=8)
            ax.set_ylabel("Actual", fontsize=8)
            thresh = cm.max() / 2.0
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    color = "white" if cm[i, j] > thresh else "black"
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for ax in axes[n:]:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(f"{self.prefix}_confusion_matrices.png", dpi=150)
        plt.close(fig)

    # Plot side-by-side model metric comparison
    def plot_model_comparison(self, results_df):
        metrics = ["Test Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1 (Weighted)"]
        x = np.arange(len(results_df))
        width = 0.2
        fig, ax = plt.subplots(figsize=(10, 5))
        for i, metric in enumerate(metrics):
            ax.bar(x + i * width, results_df[metric], width=width, label=metric)
        ax.set_title(f"{self.dataset_name} - Model Comparison")
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(results_df["Model"], rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(f"{self.prefix}_model_comparison.png", dpi=150)
        plt.close(fig)