import os
import json
import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any

class LocalFeatureStore:
    def __init__(self, base_path: str = "data/feature_store"):
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        self.metadata_file = os.path.join(base_path, "metadata.json")
        self._load_metadata()
    
    def _load_metadata(self):
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {"feature_groups": {}, "created_at": datetime.now().isoformat()}
            self._save_metadata()
    
    def _save_metadata(self):
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
    
    def create_feature_group(self, name: str, description: str = "", primary_key: list = None):
        fg_path = os.path.join(self.base_path, name)
        os.makedirs(fg_path, exist_ok=True)
        
        self.metadata["feature_groups"][name] = {
            "description": description,
            "primary_key": primary_key or [],
            "created_at": datetime.now().isoformat(),
            "version": 1
        }
        self._save_metadata()
        return FeatureGroup(name, fg_path, self)
    
    def get_feature_group(self, name: str) -> Optional['FeatureGroup']:
        if name in self.metadata["feature_groups"]:
            fg_path = os.path.join(self.base_path, name)
            return FeatureGroup(name, fg_path, self)
        return None
    
    def list_feature_groups(self) -> list:
        return list(self.metadata["feature_groups"].keys())


class FeatureGroup:
    def __init__(self, name: str, path: str, store: LocalFeatureStore):
        self.name = name
        self.path = path
        self.store = store
        self.data_file = os.path.join(path, "data.parquet")
    
    def insert(self, df: pd.DataFrame, overwrite: bool = False):
        if os.path.exists(self.data_file) and not overwrite:
            existing_df = pd.read_parquet(self.data_file)
            df = pd.concat([existing_df, df]).drop_duplicates()
        
        df.to_parquet(self.data_file, index=False)
        
        self.store.metadata["feature_groups"][self.name]["last_updated"] = datetime.now().isoformat()
        self.store.metadata["feature_groups"][self.name]["row_count"] = len(df)
        self.store._save_metadata()
    
    def read(self, columns: list = None) -> pd.DataFrame:
        if not os.path.exists(self.data_file):
            return pd.DataFrame()
        
        df = pd.read_parquet(self.data_file)
        if columns:
            df = df[columns]
        return df
    
    def get_latest(self, n: int = 1) -> pd.DataFrame:
        df = self.read()
        if df.empty:
            return df
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp', ascending=False)
        elif 'date' in df.columns:
            df = df.sort_values('date', ascending=False)
        return df.head(n)


class HopsworksFeatureStore:
    def __init__(self, api_key: str = None, project: str = None):
        self.api_key = api_key or os.environ.get("HOPSWORKS_API_KEY")
        self.project = project or os.environ.get("HOPSWORKS_PROJECT")
        self._connection = None
        self._fs = None
    
    def connect(self):
        try:
            import hopsworks
            self._connection = hopsworks.login(api_key_value=self.api_key)
            self._fs = self._connection.get_feature_store()
            return True
        except ImportError:
            print("Hopsworks not installed. Using local feature store.")
            return False
        except Exception as e:
            print(f"Failed to connect to Hopsworks: {e}")
            return False
    
    def get_or_create_feature_group(self, name: str, version: int = 1, 
                                     description: str = "", primary_key: list = None):
        if self._fs is None:
            raise ConnectionError("Not connected to Hopsworks")
        
        try:
            fg = self._fs.get_feature_group(name=name, version=version)
        except:
            fg = self._fs.create_feature_group(
                name=name,
                version=version,
                description=description,
                primary_key=primary_key or [],
                online_enabled=False
            )
        return fg


def get_feature_store(use_hopsworks: bool = False, **kwargs):
    if use_hopsworks:
        api_key = kwargs.get('api_key') or os.environ.get("HOPSWORKS_API_KEY")
        if api_key:
            hs = HopsworksFeatureStore(**kwargs)
            if hs.connect():
                return hs
    return LocalFeatureStore()
