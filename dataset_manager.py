import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


class DataSetManager:
    def __init__(self, file_path, target_col, name, drop_cols=None, binary_normal_label=None, max_rows=None, test_size=0.2, random_state=42):
        self.file_path = file_path
        self.target_col = target_col
        self.name = name
        self.drop_cols = drop_cols or []
        self.binary_normal_label = binary_normal_label
        self.max_rows = max_rows
        self.test_size = test_size
        self.random_state = random_state
        self.df = None
        self.label_encoder = LabelEncoder()
        self.class_names = None

    # Load CSV and normalize raw markers
    def load_data(self):
        df = pd.read_csv(self.file_path, na_values=["?", "NA", "N/A", "inf", "-inf", "Infinity", "-Infinity"], low_memory=False)
        df.columns = df.columns.str.strip()
        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in {self.file_path}.")
        df = df[df[self.target_col].notna()].copy()
        df = df[df[self.target_col].astype(str).str.strip() != self.target_col]
        if self.drop_cols:
            existing_drops = [c for c in self.drop_cols if c in df.columns]
            df = df.drop(columns=existing_drops)
        if self.max_rows and len(df) > self.max_rows:
            df = df.sample(n=self.max_rows, random_state=self.random_state).reset_index(drop=True)
        self.df = df
        return df

    # Inspect dataset health and class balance
    def inspect(self):
        print(f"\n=== Dataset: {self.name} ===")
        print(f"Shape: {self.df.shape}")
        print(f"Duplicate rows: {self.df.duplicated().sum()}")
        print(f"Total missing values: {self.df.isna().sum().sum()}")
        num_df = self.df.select_dtypes(include=[np.number])
        inf_count = np.isinf(num_df.to_numpy(dtype=float, copy=False)).sum() if not num_df.empty else 0
        print(f"Total infinite values: {inf_count}")
        print("Class distribution:")
        print(self.df[self.target_col].value_counts())

    # Clean duplicates/infs and split before fitting preprocessors
    def prepare_data(self):
        df = self.df.drop_duplicates().copy()
        y_raw = df[self.target_col].astype(str).str.strip()
        if self.binary_normal_label is not None:
            y_raw = np.where(y_raw.str.lower() == self.binary_normal_label.lower(), "Benign", "Attack")
        y = self.label_encoder.fit_transform(y_raw)
        self.class_names = [str(c) for c in self.label_encoder.classes_]

        X = df.drop(columns=[self.target_col]).copy()
        for col in X.columns:
            if X[col].dtype == object:
                converted = pd.to_numeric(X[col], errors="coerce")
                if converted.notna().mean() > 0.8:
                    X[col] = converted

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in X.columns if c not in num_cols]
        if num_cols:
            X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan)

        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        # Fit imputers and encoders strictly on training data
        train_parts, test_parts = [], []
        if num_cols:
            num_imputer = SimpleImputer(strategy="median")
            X_train_num = num_imputer.fit_transform(X_train_df[num_cols])
            X_test_num = num_imputer.transform(X_test_df[num_cols])
            train_parts.append(X_train_num)
            test_parts.append(X_test_num)
        if cat_cols:
            cat_imputer = SimpleImputer(strategy="most_frequent")
            X_train_cat_imp = cat_imputer.fit_transform(X_train_df[cat_cols].astype(str))
            X_test_cat_imp = cat_imputer.transform(X_test_df[cat_cols].astype(str))
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            train_parts.append(encoder.fit_transform(X_train_cat_imp))
            test_parts.append(encoder.transform(X_test_cat_imp))

        X_train_unscaled = np.hstack(train_parts)
        X_test_unscaled = np.hstack(test_parts)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_unscaled)
        X_test_scaled = scaler.transform(X_test_unscaled)

        return {
            "X_train_unscaled": X_train_unscaled,
            "X_test_unscaled": X_test_unscaled,
            "X_train_scaled": X_train_scaled,
            "X_test_scaled": X_test_scaled,
            "y_train": y_train,
            "y_test": y_test,
            "class_names": self.class_names,
            "raw_X_num": X[num_cols] if num_cols else pd.DataFrame(),
            "raw_y": y_raw
        }