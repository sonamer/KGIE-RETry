import torch
import numpy as np

class KGIEDataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.df = df
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        user_id = np.asarray(self.df.iloc[idx]['userID'], dtype=np.int64)
        item_id = np.asarray(self.df.iloc[idx]['itemID'], dtype=np.int64)
        label = np.asarray(self.df.iloc[idx]['label'], dtype=np.float32)
        return user_id, item_id, label
