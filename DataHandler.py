"""
DataHandler.py - Fixed Index Error Version
==========================================
1. [Fix] Perform sequence mapping BEFORE generating SVD embeddings.
2. [Fix] Pass 'trn_mapped' to SVD instead of raw 'trn_seq'.
"""
import pickle
import numpy as np
import torch
import torch.utils.data as data
import torch.nn.functional as F
import os
import glob
import random
from typing import List, Tuple
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

class SequenceAugmenter:
    @staticmethod
    def crop(seq: List[int], time_seq: List[float], ratio: float = 0.15) -> Tuple[List, List]:
        if len(seq) <= 3: return seq, time_seq
        crop_len = max(1, int(len(seq) * ratio))
        return seq[crop_len:], time_seq[crop_len:]
    @staticmethod
    def mask(seq: List[int], ratio: float = 0.15) -> List[int]:
        return [0 if random.random() < ratio else s for s in seq]
    @staticmethod
    def reorder(seq: List[int], time_seq: List[float], ratio: float = 0.1) -> Tuple[List, List]:
        seq, time_seq = list(seq), list(time_seq)
        for i in range(len(seq) - 1):
            if random.random() < ratio:
                seq[i], seq[i+1] = seq[i+1], seq[i]
                time_seq[i], time_seq[i+1] = time_seq[i+1], time_seq[i]
        return seq, time_seq
    @staticmethod
    def substitute(seq: List[int], n_items: int, ratio: float = 0.1) -> List[int]:
        return [random.randint(1, n_items-1) if random.random() < ratio else s for s in seq]

class TrainDataset(data.Dataset):
    def __init__(self, u2seq, u2time, max_len, n_items, aug_prob=0.0):
        self.max_len = max_len
        self.n_items = n_items
        self.aug_prob = aug_prob
        self.augmenter = SequenceAugmenter()
        self.samples = []
        for user, seq in u2seq.items():
            if len(seq) < 2: continue
            time_seq = u2time.get(user, [0.5]*len(seq)) if u2time else [0.5]*len(seq)

            for i in range(max(1, len(seq) - max_len), len(seq)):
                self.samples.append({
                    'seq': seq[:i],
                    'time': time_seq[:i] if len(time_seq) >= i else [0.5]*i,
                    'target': seq[i]
                })

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        seq, time_seq = list(sample['seq']), list(sample['time'])

        if len(seq) > 3 and self.aug_prob > 0 and random.random() < self.aug_prob:
            aug_type = random.randint(0, 3)
            if aug_type == 0: seq, time_seq = self.augmenter.crop(seq, time_seq)
            elif aug_type == 1: seq = self.augmenter.mask(seq)
            elif aug_type == 2: seq, time_seq = self.augmenter.reorder(seq, time_seq)
            else: seq = self.augmenter.substitute(seq, self.n_items)

        seq = seq[-self.max_len:]
        time_seq = time_seq[-self.max_len:]
        pad = self.max_len - len(seq)

        return (torch.LongTensor([0]*pad + seq),
                torch.LongTensor([0]*pad + [1]*len(seq)),
                torch.FloatTensor([0.0]*pad + time_seq),
                torch.tensor(sample['target'], dtype=torch.long),
                torch.tensor(sample['target']))

class EvalDataset(data.Dataset):
    def __init__(self, u2seq, u2time, u2answer, max_len):
        self.u2seq = u2seq
        self.u2time = u2time
        self.u2answer = u2answer
        self.max_len = max_len
        self.users = sorted([u for u in u2seq if u in u2answer and u2answer[u]])

    def __len__(self): return len(self.users)

    def __getitem__(self, idx):
        u = self.users[idx]
        seq = self.u2seq.get(u, [])[-self.max_len:]
        if not seq: seq = [0]

        tm = self.u2time.get(u, [])[-len(seq):] if self.u2time else [0.5]*len(seq)
        if len(tm) < len(seq): tm = [0.5] * (len(seq) - len(tm)) + tm

        pad = self.max_len - len(seq)
        lbl = self.u2answer[u]
        lbl = lbl[0] if isinstance(lbl, list) else lbl

        return (torch.LongTensor([0]*pad + seq),
                torch.LongTensor([0]*pad + [1]*len(seq)),
                torch.FloatTensor([0.0]*pad + tm),
                torch.tensor(lbl, dtype=torch.long),
                torch.tensor(lbl, dtype=torch.long))

class DataHandler:
    def __init__(self, args):
        self.args = args
        self.predir = os.path.join(args.path, args.data)
        self.image_feats, self.text_feats, self.pretrained_emb = None, None, None
        self.item_map, self.n_items = {}, 0
        self._load()

    def _load_pickle(self, name):
        path = os.path.join(self.predir, name)
        if os.path.exists(path):
            with open(path, 'rb') as f: return pickle.load(f)
        return None

    def _find_file(self, patterns):
        for pattern in patterns:
            matches = glob.glob(os.path.join(self.predir, pattern))
            if matches: return matches[0]
        return None

    def _normalize_time(self, time_dict):
        if not time_dict: return None
        all_times = np.array([t for ts in time_dict.values() for t in ts], dtype=np.float32)
        if len(all_times) == 0: return None
        q1, q99 = np.percentile(all_times, [1, 99])
        normalized = {}
        for user, times in time_dict.items():
            times_arr = np.array(times, dtype=np.float32)
            times_norm = np.clip((times_arr - q1) / (q99 - q1 + 1e-8), 0, 1)
            normalized[user] = times_norm.tolist()
        return normalized

    def _map_sequences(self, seq_dict):
        return {user: [self.item_map[x] for x in seq if x in self.item_map] for user, seq in seq_dict.items()}

    def _generate_svd_embeddings(self, trn_seq, num_items, dim):
        print("  [Data] Generating SVD embeddings...")
        row, col, data = [], [], []
        # Uses MAPPED sequences now, so u and v are guaranteed to be within [1, n_items-1]
        for seq in trn_seq.values():
            for i in range(len(seq) - 1):
                u, v = seq[i], seq[i+1]
                if u > 0 and v > 0:
                    row.append(u - 1)
                    col.append(v - 1)
                    data.append(1.0)

        if not row:
            print("  [Warning] No valid transitions for SVD.")
            return None

        # SVD on Item-Item Co-occurrence
        adj = csr_matrix((data, (row, col)), shape=(num_items-1, num_items-1))
        k = min(dim, num_items-2)
        try:
            u, s, vt = svds(adj, k=k)
            emb = u * np.sqrt(s)
            # Pad index 0 and dimension
            full_emb = np.vstack([np.zeros((1, k)), emb])
            if dim > k:
                pad = np.zeros((num_items, dim - k))
                full_emb = np.hstack([full_emb, pad])
            print(f"  [Data] SVD Generated: {full_emb.shape}")
            return torch.FloatTensor(full_emb)
        except Exception as e:
            print(f"  [Warning] SVD Failed: {e}")
            return None

    def _load(self):
        trn_seq = self._load_pickle('trn_sequences.pkl')
        val_data = self._load_pickle('val_data.pkl')
        tst_data = self._load_pickle('tst_data.pkl')
        time_raw = self._load_pickle('time_intervals.pkl')

        if trn_seq is None or val_data is None or tst_data is None:
            raise FileNotFoundError(f"Required data files not found in {self.predir}")

        items = set()
        for s in trn_seq.values(): items.update(s)
        for s in val_data['inputs'].values(): items.update(s)
        self.item_map = {old: i+1 for i, old in enumerate(sorted(items))}
        self.n_items = len(self.item_map) + 1

        # [CRITICAL FIX] Map sequences FIRST
        trn_mapped = self._map_sequences(trn_seq)

        # [CRITICAL FIX] Pass mapped sequences to SVD generator
        self.pretrained_emb = self._generate_svd_embeddings(trn_mapped, self.n_items, self.args.latdim)

        modal_configs = [('Image', ['image_feat.npy', 'image_feats.npy'], 'image_feats'),
                         ('Text', ['text_feat.npy', 'text_feats.npy'], 'text_feats')]
        for name, patterns, attr in modal_configs:
            filepath = self._find_file(patterns)
            if filepath:
                raw = np.load(filepath).astype(np.float32)
                feats = torch.zeros((self.n_items, raw.shape[1]))
                for old_id, new_id in self.item_map.items():
                    if old_id < len(raw): feats[new_id] = torch.from_numpy(raw[old_id])
                setattr(self, attr, F.normalize(feats, dim=1))
                print(f"  Loaded {name} features: {feats.shape}")

        time_norm = self._normalize_time(time_raw)

        # trn_mapped is already done above
        val_inputs = self._map_sequences(val_data['inputs'])

        def map_targets(target_dict):
            mapped = {}
            for u, t in target_dict.items():
                if isinstance(t, list):
                    mapped[u] = [self.item_map[x] for x in t if x in self.item_map]
                elif t in self.item_map:
                    mapped[u] = [self.item_map[t]]
            return mapped

        val_targets = map_targets(val_data['targets'])
        tst_targets = map_targets(tst_data['targets'])
        tst_inputs = {u: trn_mapped.get(u, []) + val_targets.get(u, []) for u in tst_targets}

        def align_time(seq_dict, time_dict):
            if not time_dict: return None
            aligned = {}
            for u, seq in seq_dict.items():
                user_time = time_dict.get(u, [])
                if len(user_time) >= len(seq): aligned[u] = user_time[:len(seq)]
                else: aligned[u] = [0.5] * (len(seq) - len(user_time)) + user_time
            return aligned

        trn_time = align_time(trn_mapped, time_norm)
        val_time = align_time(val_inputs, time_norm)

        tst_time = {}
        for u in tst_inputs:
            if time_norm and u in time_norm:
                ut = time_norm[u]
                req = len(tst_inputs[u])
                tst_time[u] = ut[-req:] if len(ut) >= req else [0.5]*(req-len(ut)) + ut
            else: tst_time[u] = [0.5] * len(tst_inputs[u])

        self.train_loader = data.DataLoader(TrainDataset(trn_mapped, trn_time, self.args.max_len, self.n_items, self.args.aug_prob),
                                            batch_size=self.args.batch, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        self.val_loader = data.DataLoader(EvalDataset(val_inputs, val_time, val_targets, self.args.max_len),
                                          batch_size=self.args.tst_batch, pin_memory=True, num_workers=2)
        self.test_loader = data.DataLoader(EvalDataset(tst_inputs, tst_time, tst_targets, self.args.max_len),
                                           batch_size=self.args.tst_batch, pin_memory=True, num_workers=2)
        print(f"  Items: {self.n_items-1}, Train: {len(self.train_loader.dataset)}")