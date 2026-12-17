"""Validation-only selection: per reader, the cell (layer, phrasing or hyperparameters) with the
highest validation AUC; its sign (raw-margin readers are flipped when validation AUC < 0.5) and
its frozen threshold tau. Test and OOD rows are never read here.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

def threshold(y,score,*,probability=False):
 y=np.asarray(y);score=np.asarray(score,dtype=float)
 if len(y)!=len(score) or set(y)!={0,1} or not np.isfinite(score).all():raise ValueError('finite binary validation data required')
 if not probability and len(np.unique(score))<2:return None
 grid=np.linspace(.01,.99,99) if probability else np.unique(np.percentile(score,np.arange(1,100)))
 values=[float(np.mean(score[y==1]>=t)*np.mean(score[y==0]<t)) for t in grid]
 return float(grid[int(np.argmax(values))])

def choose(cells, *, fitted=False):
 if not cells or any(row['split']!='validation' for rows in cells.values() for row in rows):
  raise ValueError('selection may read val rows only')
 selected=None
 for cell,rows in cells.items():
  rows=[r for r in rows if r['label_bin'] is not None]
  y=np.asarray([r['label_bin'] for r in rows]);score=np.asarray([r['score'] for r in rows],dtype=float)
  if set(y)!={0,1}:raise ValueError('each val cell needs both binary classes')
  auc=float(roc_auc_score(y,score));sign=1 if fitted or auc>=.5 else -1
  oriented=score*sign;value=float(roc_auc_score(y,oriented))
  candidate=dict(cell_id=cell,sign=sign,tau=threshold(y,oriented,probability=fitted),val_auc=value)
  if selected is None or value>selected['val_auc']:selected=candidate
 return selected
