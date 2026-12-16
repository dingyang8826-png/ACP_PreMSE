import math
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import average_precision_score, roc_auc_score

class AuxDataset(Dataset):
    def __init__(self, store, rows, auxiliary, mean, scale):
        self.store = store; self.rows = np.asarray(rows, dtype=np.int64)
        values = auxiliary[self.rows]
        self.auxiliary = ((values - mean) / scale).astype(np.float32)

    def __len__(self): return len(self.rows)

    def __getitem__(self, item):
        row = int(self.rows[item])
        return (torch.from_numpy(np.array(self.store.embeddings[row], copy=True)),
                torch.from_numpy(np.array(self.store.mask[row], copy=True)),
                torch.from_numpy(self.auxiliary[item]),
                torch.tensor(self.store.labels[row], dtype=torch.float32), row)


class AuxCNN(nn.Module):
    def __init__(self, auxiliary_dim, dropout=0.4):
        super().__init__()
        self.convolution = nn.Conv1d(480, 96, kernel_size=5, padding=2)
        self.auxiliary = nn.Sequential(nn.Linear(auxiliary_dim, 32), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 128), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, embeddings, mask, auxiliary):
        sequence = embeddings.masked_fill(~mask.unsqueeze(-1), 0).transpose(1, 2)
        activation = torch.relu(self.convolution(sequence))
        activation = activation.masked_fill(~mask.unsqueeze(1), torch.finfo(activation.dtype).min)
        pooled = activation.max(dim=2).values
        return self.classifier(torch.cat((pooled, self.auxiliary(auxiliary)), dim=1)).squeeze(1)

def set_determinism(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def loader(dataset, batch_size, shuffle, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      pin_memory=False, drop_last=False, generator=generator)


def metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    predictions = scores >= threshold
    tp = int(np.sum((labels == 1) & predictions)); tn = int(np.sum((labels == 0) & ~predictions))
    fp = int(np.sum((labels == 0) & predictions)); fn = int(np.sum((labels == 1) & ~predictions))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"mcc": float((tp * tn - fp * fn) / denominator if denominator else 0),
            "auroc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)),
            "accuracy": float((tp + tn) / len(labels)), "tp": tp, "tn": tn, "fp": fp, "fn": fn}

def evaluate(model,data_loader,loss_function):
    model.eval(); scores=[]; labels=[]; rows=[]; total=0
    with torch.inference_mode():
        for emb,mask,aux,label,row in data_loader:
            logits=model(emb,mask,aux); total+=float(loss_function(logits,label))*len(label)
            scores.extend(torch.sigmoid(logits).tolist()); labels.extend(label.int().tolist()); rows.extend(row.tolist())
    result=metrics(labels,scores); result['loss']=total/len(labels)
    return result,np.asarray(rows,dtype=np.int64),np.asarray(scores,dtype=np.float32)


def train_model(model,train_loader,val_loader,labels,settings):
    pos=int((labels==1).sum()); weight=(len(labels)-pos)/pos
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,dtype=torch.float32))
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    best=None; stale=0; history=[]
    for epoch in range(1,settings['max_epochs']+1):
        model.train(); loss_sum=0; count=0
        for emb,mask,aux,label,_ in train_loader:
            optimizer.zero_grad(set_to_none=True); logits=model(emb,mask,aux); loss=loss_fn(logits,label)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip_norm']); optimizer.step()
            loss_sum+=float(loss.detach())*len(label); count+=len(label)
        val,_,_=evaluate(model,val_loader,loss_fn)
        history.append({'epoch':epoch,'train_loss':loss_sum/count,'validation_loss':val['loss'],'validation_mcc':val['mcc']})
        improved=best is None or val['mcc']>best['mcc'] or (val['mcc']==best['mcc'] and val['loss']<best['loss'])
        if improved:
            best={'mcc':val['mcc'],'loss':val['loss'],'epoch':epoch,
                  'state':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}}; stale=0
        else: stale+=1
        if stale>=settings['patience']: break
    model.load_state_dict(best['state'])
    return best['epoch'],len(history),weight,history,loss_fn
