from dataset_manager import DataSetManager
from model_benchmark import ModelBenchmark
from visualizer import Visualizer


# Configure your downloaded CSV file paths here
DATASETS = [
    {
        "name": "CSE-CIC-IDS2018",
        "file_path": "data/02-14-2018.csv",
        "target_col": "Label",
        "drop_cols": ["Timestamp"],
        "binary_normal_label": "Benign",
        "max_rows": 50000,
    },
    {
        "name": "Web Phishing",
        "file_path": "data/dataset_phishing.csv",
        "target_col": "status",
        "drop_cols": ["url"],
        "binary_normal_label": None,
        "max_rows": None,
    },
    {
        "name": "Android Malware",
        "file_path": "data/drebin-215-dataset-5560malware-9476-benign.csv",
        "target_col": "class",
        "drop_cols": [],
        "binary_normal_label": None,
        "max_rows": None,
    },
]


def run_pipeline(cfg):
    manager = DataSetManager(
        file_path=cfg["file_path"],
        target_col=cfg["target_col"],
        name=cfg["name"],
        drop_cols=cfg["drop_cols"],
        binary_normal_label=cfg["binary_normal_label"],
        max_rows=cfg["max_rows"],
    )
    manager.load_data()
    manager.inspect()
    data = manager.prepare_data()

    viz = Visualizer(cfg["name"])
    viz.plot_class_distribution(data["raw_y"])
    viz.plot_correlation_heatmap(data["raw_X_num"])
    viz.plot_feature_distribution(data["raw_X_num"], data["raw_y"])

    benchmark = ModelBenchmark()
    results_df, conf_matrices = benchmark.run(data)
    print("\nModel Comparison Results:")
    print(results_df.to_string(index=False))

    benchmark.save_results(cfg["name"])
    viz.plot_confusion_matrices(conf_matrices, data["class_names"])
    viz.plot_model_comparison(results_df)


if __name__ == "__main__":
    for dataset_cfg in DATASETS:
        run_pipeline(dataset_cfg)