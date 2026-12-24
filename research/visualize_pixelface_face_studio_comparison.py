from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.spatial import cKDTree
from dense_ply_io import read_ply
from score_cross_dataset_ratios import uv_assets
from score_dense_benchmark import vgg_reference
from score_pixelface_surface_sample import anchor_points
from score_realdenseface_shape_correction_surface import similarity_transform
from score_pixelface_armse_style_sample import sample_surface

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'research-data';CAP=DATA/'pixelface-public'
OUT=ROOT/'outputs/pixelface-face-studio-matched-comparison.png'

def main():
 raw=loadmat(CAP/'sample/mesh/fusion/gt.mat')['new_kpt_gt_obj'][0,0]
 scan=np.asarray(raw['v'],float);sf=np.asarray(raw['f'],int)-1;k=scan[np.asarray(raw['kpt_ind'],int).ravel()-1]
 target=k[[82,83,55,58]];tip=k[46];iwd=np.linalg.norm(target[2]-target[3])
 gt=sample_surface(scan,sf,557)
 uv_template,uv_faces,_,uv_anchors,_,_=uv_assets(DATA);vgg_template,vgg_faces,vgg_anchors=vgg_reference(DATA,uv_anchors)
 fs=json.loads((CAP/'facestudio-meshes.json').read_text(encoding='utf-8'))
 models=[]
 for label,run,anchors in [('UVFaceFusion','uvfacefusion',uv_anchors),('VGGTFace','vggtface',vgg_anchors)]:
  p,faces=read_ply(DATA/'dense-benchmark'/run/'pixelface-public-all/subjects/0/result.ply')
  R,s,t=similarity_transform(anchor_points(p,anchors),target);models.append((label,s*p@R+t,faces))
 for item in fs['outputs']:
  p=np.asarray(item['positionsCm']).reshape(468,3);faces=np.asarray(item['triangles'],int).reshape(-1,3)
  R,s,t=similarity_transform(p[[129,358,133,362]],target)
  models.append((item['name'],s*p@R+t,faces))
 views=[((0,1),'X / IWD','Y / IWD','Frontal'),((2,1),'Depth / IWD','Y / IWD','Profile')]
 fig,axs=plt.subplots(2,1+len(models),figsize=(3.35*(1+len(models)),7.2),constrained_layout=True)
 for row,(xy,xlab,ylab,view_name) in enumerate(views):
  crop=gt[np.linalg.norm(gt-tip,axis=1)<=.75*iwd]
  ax=axs[row,0];ax.scatter((crop[:,xy[0]]-tip[xy[0]])/iwd,(crop[:,xy[1]]-tip[xy[1]])/iwd,s=2,c='#667085',alpha=.7)
  ax.set(title='Pixel-Face scan · '+view_name,xlabel=xlab,ylabel=ylab,aspect='equal');ax.grid(alpha=.15)
 scatter=None
 for col,(name,p,faces) in enumerate(models,start=1):
  sampled=sample_surface(p,faces,700+col)
  sampled=sampled[np.linalg.norm(sampled-tip,axis=1)<=.75*iwd]
  d=cKDTree(gt[np.linalg.norm(gt-tip,axis=1)<=.75*iwd]).query(sampled,workers=-1)[0]/iwd
  for row,(xy,xlab,ylab,view_name) in enumerate(views):
   ax=axs[row,col];crop=gt[np.linalg.norm(gt-tip,axis=1)<=.75*iwd]
   ax.scatter((crop[:,xy[0]]-tip[xy[0]])/iwd,(crop[:,xy[1]]-tip[xy[1]])/iwd,s=1.5,c='#c3cbd5',alpha=.35)
   scatter=ax.scatter((sampled[:,xy[0]]-tip[xy[0]])/iwd,(sampled[:,xy[1]]-tip[xy[1]])/iwd,s=3,c=d,cmap='magma',vmin=0,vmax=.25)
   short=name.replace('Face Studio generic three-view fusion','FS generic').replace('Face Studio perspective-aware three-view fusion','FS perspective').replace('Face Studio photo path with thin-profile prior','FS photo prior')
   ax.set_title(short,fontsize=9);ax.set(xlabel=xlab,ylabel=ylab,aspect='equal');ax.grid(alpha=.15)
 fig.colorbar(scatter,ax=axs.ravel().tolist(),label='Prediction-to-scan sampled distance / IWD',shrink=.78)
 fig.suptitle('Matched three-view Pixel-Face reconstruction · one person · shared four-landmark alignment · 0.75-IWD nose crop')
 OUT.parent.mkdir(exist_ok=True);fig.savefig(OUT,dpi=170);print(OUT)
if __name__=='__main__':main()
