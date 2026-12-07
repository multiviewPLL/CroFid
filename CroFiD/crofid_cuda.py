"""Float64 CUDA kernels for CroFiD feature learning and disambiguation."""
from dataclasses import dataclass
from math import ceil, isqrt
import numpy as np
import torch

EPS=1e-12
DTYPE=torch.float64

def tensor(x,device):return torch.as_tensor(np.ascontiguousarray(x),dtype=DTYPE,device=device)
def kernel(x,y,scale):
 d=((x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*(x@y.T)).clamp_min_(0)
 return torch.exp(d/(-2*scale))

def forward(x,w1,w2):
 hidden=(x@w1).clamp_min(0);activation=torch.sigmoid(hidden@w2)
 return x*((1+activation)/1.5),hidden,activation

def episode(gram,targets):
 total=len(gram);half=total//2;left,right=slice(0,half),slice(half,total)
 loss=torch.zeros((),dtype=DTYPE,device=gram.device);grad=torch.zeros_like(gram)
 for ref,held in [(left,right),(right,left)]:
  support=gram[ref,ref];cross=gram[held,ref];size=len(support)
  shift=support.trace()/(size*np.sqrt(size));matrix=support.clone();matrix.diagonal().add_(shift.clamp_min(EPS))
  factor=torch.linalg.cholesky(matrix)
  response=torch.cholesky_solve(cross.T,factor).T
  predicted=response@targets[ref,ref];observed=targets[held,ref]
  loss+=((response*(predicted-2*observed)).sum()+targets[held,held].trace())/total
  dcross=torch.cholesky_solve(((2/total)*(predicted-observed)).T,factor).T
  dsupport=-response.T@dcross
  if shift.item()>EPS:dsupport.diagonal().add_(dsupport.trace()/(size*np.sqrt(size)))
  grad[held,ref]+=dcross;grad[ref,ref]+=dsupport
 return loss,grad

def loss_and_grad(x,targets,scale,w1,w2):
 z,hidden,activation=forward(x,w1,w2);gram=kernel(z,z,scale)
 loss,dgram=episode(gram,targets)
 dd=-gram*(dgram+dgram.T)/(2*scale)
 dz=2*(dd.sum(1)[:,None]*z-dd@z)
 dlogit=(dz*x/1.5)*activation*(1-activation)
 return loss,(x.T@((dlogit@w2.T)*(hidden>0)),hidden.T@dlogit)

@dataclass
class View:
 center:np.ndarray
 scale:np.ndarray
 w1:torch.Tensor
 w2:torch.Tensor
 length_squared:float
 reference:torch.Tensor
 def cross(self,x):
  a=tensor(np.arcsinh((np.asarray(x,dtype=np.float64)-self.center)/self.scale),self.w1.device)
  return kernel(forward(a,self.w1,self.w2)[0],self.reference,self.length_squared)

def fit_view(x,classes,seed,epochs,device):
 x=np.asarray(x,dtype=np.float64);n,d=x.shape
 center=np.median(x,axis=0);deviation=np.median(abs(x-center),axis=0);std=x.std(axis=0)
 scale=np.where(deviation>EPS,deviation,np.where(std>EPS,std,1.))
 a=tensor(np.arcsinh((x-center)/scale),device)
 if n>1:
  dist=((a*a).sum(1)[:,None]+(a*a).sum(1)[None,:]-2*(a@a.T)).clamp_min(0)
  ix=torch.triu_indices(n,n,1,device=device);pairs=dist[ix[0],ix[1]]
  value=float(torch.quantile(pairs,.5))
  if value<=EPS:
   positive=pairs[pairs>EPS];value=float(torch.quantile(positive,.5)) if len(positive) else 1.
  del dist,ix,pairs
 else:value=1.
 rng=np.random.default_rng(seed)
 w1=tensor(rng.uniform(-1/np.sqrt(d),1/np.sqrt(d),(d,2*classes)),device)
 w2=torch.zeros((2*classes,d),dtype=DTYPE,device=device)
 first=[torch.zeros_like(w1),torch.zeros_like(w2)];second=[torch.zeros_like(w1),torch.zeros_like(w2)]
 step=0
 if n>1 and bool(torch.any(a)):
  for _ in range(epochs):
   for idx in np.array_split(rng.permutation(n),ceil(n/128)):
    if len(idx)<2:continue
    b=a[torch.as_tensor(idx,device=device)]
    _,gradients=loss_and_grad(b,b@b.T/d,value,w1,w2);step+=1
    for w,g,m,v in zip((w1,w2),gradients,first,second):
     m.mul_(.9).add_(.1*g);v.mul_(.999).add_(.001*g*g)
     w.mul_(1-.001*.0001)
     w.sub_((.001/(1-.9**step))*m/(torch.sqrt(v/(1-.999**step))+1e-8))
 return View(center,scale,w1,w2,value,forward(a,w1,w2)[0])

def project(scores,mask):
 positive=scores.clamp_min(0)*mask;mass=positive.sum(1,keepdim=True)
 positive=torch.where(mass>0,positive,mask.to(DTYPE))
 return positive/positive.sum(1,keepdim=True)

def probabilities(scores):
 v=scores.clamp_min(0).square();empty=v.sum(1)==0;v[empty]=1
 return v/v.sum(1,keepdim=True)

def neighbors(gram,k):
 n=len(gram);width=min(k,n-1)
 if width<=0 or not bool(torch.any(gram.diagonal())):return torch.empty((n,0),device=gram.device,dtype=torch.long),torch.empty((n,0),device=gram.device,dtype=DTYPE)
 diag=gram.diagonal();dist=diag[:,None]+diag[None,:]-2*gram;dist.diagonal().fill_(torch.inf)
 ids=[];vals=[];row=torch.arange(n,device=gram.device)
 for _ in range(width):
  choice=dist.argmin(1);ids.append(choice);vals.append(dist[row,choice]);dist[row,choice]=torch.inf
 return torch.stack(ids,1),torch.stack(vals,1)

def graph(gram,k):
 ids,ds=neighbors(gram,k);n=len(gram);device=gram.device
 if ids.shape[1]==0:return torch.eye(n,dtype=DTYPE,device=device).to_sparse_coo()
 keep=ds<=torch.quantile(ds[:,-1].contiguous(),.9)
 src,pos=keep.nonzero(as_tuple=True);dst=ids[src,pos]
 isolated=(~keep.any(1))&(torch.bincount(dst,minlength=n)==0)
 extra=isolated.nonzero(as_tuple=True)[0];src=torch.cat((src,extra));dst=torch.cat((dst,ids[isolated,0]))
 # Add reciprocal edges before setting the diagonal, exactly as the SciPy graph.
 index=torch.stack((torch.cat((src,dst)),torch.cat((dst,src))))
 val=torch.ones(index.shape[1],dtype=DTYPE,device=device)
 g=torch.sparse_coo_tensor(index,val,(n,n),device=device).coalesce()
 diag=torch.arange(n,device=device)
 index=torch.cat((g.indices(),torch.stack((diag,diag))),1);val=torch.cat((g.values(),torch.ones(n,dtype=DTYPE,device=device)))
 mass=torch.zeros(n,dtype=DTYPE,device=device).scatter_add_(0,index[0],val)
 return torch.sparse_coo_tensor(index,val/mass[index[0]],(n,n),device=device).coalesce()

def brier_weights(q,ids):
 v=len(ids);w=np.full(v,1/v)
 if v==1 or len(q)<2:return tensor(w,q.device)
 fallback=(q.sum(0)-q)/(len(q)-1)
 residual=torch.stack([(q[ix].mean(1) if ix.shape[1] else fallback)-q for ix in ids]).reshape(v,-1)
 cov=(residual@residual.T).cpu().numpy()
 for _ in range(100):
  grad=2*(cov@w)-1/w;tangent=grad[:-1]-grad[-1]
  if np.max(abs(tangent))<=1e-9:return tensor(w/w.sum(),q.device)
  hess=2*cov+np.diag(1/w**2)
  reduced=hess[:-1,:-1]-hess[-1,:-1]-hess[:-1,-1,None]+hess[-1,-1]
  dx=np.linalg.solve(reduced,-tangent);direction=np.r_[dx,-dx.sum()];slope=tangent@dx
  if -slope<=1e-20:return tensor(w/w.sum(),q.device)
  neg=direction<0;step=min(1.,.99*np.min(-w[neg]/direction[neg]))
  linear=2*w@cov@direction;quadratic=direction@cov@direction
  for _ in range(60):
   delta=step*linear+step**2*quadratic-np.log1p(step*direction/w).sum()
   if delta<=.01*step*slope:break
   step*=.5
  else:raise ArithmeticError('View-weight line search failed')
  w+=step*direction
 raise ArithmeticError('View-weight Newton solver did not converge')

def mixture(grams,w):
 out=torch.zeros_like(grams[0])
 for g,a in zip(grams,w):out.add_(a*g)
 return out

class Ridge:
 def __init__(self,gram,loo):
  n=len(gram);shift=max(float(gram.diagonal().mean())/np.sqrt(n),EPS)
  matrix=gram.clone();matrix.diagonal().add_(shift);self.factor=torch.linalg.cholesky(matrix)
  if loo:
   inv=torch.linalg.solve_triangular(self.factor,torch.eye(n,dtype=DTYPE,device=gram.device),upper=False)
   self.diagonal=inv.square().sum(0)
 def solve(self,q):return torch.cholesky_solve(q,self.factor)
 def press(self,q,mask):
  rem=q.sum(0)-q;values=q-self.solve(q)/self.diagonal[:,None]
  values=values/torch.sqrt((rem/max(len(q)-1,1)).clamp_min(EPS))
  result=project(values.clamp_min(EPS).square(),mask)
  invalid=(mask&(rem<=EPS)).any(1)
  result[invalid]=project(mask[invalid].to(DTYPE),mask[invalid])
  return result

def reference(grams,mask,k,rounds,rank_multiplier=64):
 q=project(mask.to(DTYPE),mask);ids=[neighbors(g,k)[0] for g in grams]
 w=brier_weights(q,ids);g=graph(mixture(grams,w),k)
 for _ in range(5):q=project(q+torch.sparse.mm(g,q),mask)
 w=brier_weights(q,ids);mixed=mixture(grams,w);g=graph(mixed,k);ridge=make_ridge(mixed,True,rank_multiplier)
 trace=[]
 for t in range(rounds):
  local=q
  for _ in range(2):local=project(local+torch.sparse.mm(g,local),mask)
  posterior=ridge.press(q,mask);beta=(t+1.)/(rounds+1.)
  log=(1-beta)*local.clamp_min(EPS).log()+beta*posterior.clamp_min(EPS).log()
  log=log.masked_fill(~mask,-torch.inf)
  combined=project(torch.exp(log-log.max(1,keepdim=True).values),mask)
  previous=q
  disagreement=min(1.,.5*float((combined-q).abs().sum(1).max()))
  if disagreement==0.:q=q.clone();eta=0.
  else:
   eta=1./(1.+disagreement)
   q=project((disagreement*q+combined)/(1.+disagreement),mask)
  trace.append(dict(round=t+1,beta=beta,eta=eta,disagreement=disagreement,max_change=float((q-previous).abs().sum(1).max())))
 return w,ridge.solve(q)/torch.sqrt(q.mean(0).clamp_min(EPS)),trace,ridge.diagnostics

def fit_grams(grams,candidates,seed=43,k=1,rounds=15,progress=None,group_count=5,rank_multiplier=64):
 device=grams[0].device;mask=torch.as_tensor(candidates,dtype=torch.bool,device=device);n=len(mask)
 groups=np.array_split(np.random.default_rng(seed).permutation(n),min(group_count,n))
 ext=torch.full(mask.shape,1/mask.shape[1],dtype=DTYPE,device=device);supported=torch.zeros_like(mask)
 group_weights=torch.full((len(groups),len(grams)),1/len(grams),dtype=DTYPE,device=device)
 group_id=torch.empty(n,dtype=torch.long,device=device);traces=[];diagnostics=[]
 for gi,held in enumerate(groups):
  ref=np.flatnonzero(~np.isin(np.arange(n),held));h=torch.as_tensor(held,device=device);r=torch.as_tensor(ref,device=device)
  group_id[h]=gi
  if not len(ref):continue
  if progress:progress('reference',gi)
  w,alpha,trace,diag=reference([g[r[:,None],r[None,:]] for g in grams],mask[r],k,rounds,rank_multiplier)
  diagnostics.append(dict(group_index=gi,**diag))
  traces.append(dict(group_index=gi,reference_size=int(len(ref)),held_indices=held.tolist(),rounds=trace))
  group_weights[gi]=w;supported[h]=mask[r].any(0)
  score=torch.zeros((len(held),mask.shape[1]),dtype=DTYPE,device=device)
  for g,a in zip(grams,w):score+=a*(g[h[:,None],r[None,:]]@alpha)
  ext[h]=probabilities(score)
 q=project(ext,mask);missing=(mask&~supported).any(1);q[missing]=project(mask[missing].to(DTYPE),mask[missing])
 if progress:progress('final_classifier',0)
 w=brier_weights(q,[neighbors(g,k)[0] for g in grams]);final_ridge=make_ridge(mixture(grams,w),False,rank_multiplier);coef=final_ridge.solve(q)
 return dict(weights=w,coefficients=coef,soft_labels=q,external_evidence=ext,group_weights=group_weights,group_id=group_id,adaptation_trace=traces,kernel_diagnostics=dict(requested_solver='nystrom',rank_multiplier=rank_multiplier,reference_models=diagnostics,final_model=final_ridge.diagnostics))

class Model:
 def __init__(self,views,fit):self.views,self.fit=views,fit
 def predict(self,query):
  coef=self.fit['coefficients'];weights=self.fit['weights']
  batch=max(1,(16*1024**2)//(8*len(coef)*len(self.views)))
  result=np.empty((len(query[0]),coef.shape[1]),dtype=np.float64)
  for start in range(0,len(result),batch):
   stop=min(len(result),start+batch)
   score=torch.zeros((stop-start,coef.shape[1]),dtype=DTYPE,device=weights.device)
   for view,w,x in zip(self.views,weights,query):score+=w*(view.cross(x[start:stop])@coef)
   result[start:stop]=probabilities(score).cpu().numpy()
  return result

def fit(train,candidates,seed=43,device='cuda:0',epochs=10,k=1,rounds=15,progress=None,group_count=5,rank_multiplier=64):
 views=[]
 for i,x in enumerate(train):
  if progress:progress('geometry',i)
  views.append(fit_view(x,candidates.shape[1],seed+1009*(i+1),epochs,device))
 grams=[kernel(v.reference,v.reference,v.length_squared) for v in views]
 result=fit_grams(grams,candidates,seed,k,rounds,progress,group_count,rank_multiplier)
 return Model(views,result)


def rank_budget(n,rank_multiplier=64):
 square=rank_multiplier**2*n;root=isqrt(square)
 return min(n,root+(root*root!=square))

class NystromRidge:
 """CUDA float64 implementation of the uploaded fixed-rank Nyström solver."""
 def __init__(self,gram,max_rank,loo):
  n=len(gram);device=gram.device;self.n=n
  self.shift=max(float(gram.diagonal().mean())/np.sqrt(n),EPS)
  residual=gram.diagonal().clone();original_trace=float(residual.sum())
  tol=np.finfo(np.float64).eps*max(1.,float(residual.max()))*max(1,n)
  factors=torch.empty((max_rank,n),dtype=DTYPE,device=device);pivots=[]
  for j in range(max_rank):
   peak=float(residual.max())
   if peak<=tol:break
   pivot=int(((residual>=peak-tol)&(residual>tol)).nonzero(as_tuple=True)[0][0])
   value=float(residual[pivot])
   column=gram[:,pivot].clone()
   if j:column-=factors[:j,pivot]@factors[:j]
   column/=np.sqrt(value)
   if pivots:column[pivots]=0.
   column[pivot]=np.sqrt(value);factors[j]=column;pivots.append(pivot)
   residual-=column*column
   if float(residual.min()) < -100*tol:raise ArithmeticError('Gram matrix is not numerically positive semidefinite')
   residual.clamp_min_(0);residual[pivots]=0.
  self.landmarks=torch.as_tensor(pivots,dtype=torch.long,device=device)
  self.rank=len(pivots);self.z=factors[:self.rank].T.contiguous()
  self.landmark_cholesky=self.z[self.landmarks,:];self.factor=None
  self.diagnostics=dict(rank=self.rank,rank_cap=max_rank,residual_trace=float(residual.sum()),relative_residual_trace=float(residual.sum())/original_trace if original_trace>0 else 0.,solver='nystrom',size=n,ridge_shift=self.shift)
  if self.rank:
   small=self.z.T@self.z;small.diagonal().add_(self.shift)
   self.factor=torch.linalg.cholesky(small)
  if loo:
   if self.rank:
    white=torch.linalg.solve_triangular(self.factor,self.z.T,upper=False)
    self.leverage=white.square().sum(0)
   else:self.leverage=torch.zeros(n,dtype=DTYPE,device=device)
   self.denominator=1.-self.leverage
   if bool((self.denominator<=0).any()) or not bool(torch.isfinite(self.denominator).all()):raise ArithmeticError('Invalid PRESS denominator')
   self.diagonal=self.denominator/self.shift
 def primal(self,q):
  if not self.rank:return torch.zeros((0,q.shape[1]),dtype=DTYPE,device=q.device)
  return torch.cholesky_solve(self.z.T@q,self.factor)
 def raw_press(self,q):return (self.z@self.primal(q)-self.leverage[:,None]*q)/self.denominator[:,None]
 def solve(self,q):
  out=torch.zeros((self.n,q.shape[1]),dtype=DTYPE,device=q.device)
  if self.rank:out[self.landmarks]=torch.linalg.solve_triangular(self.landmark_cholesky.T,self.primal(q),upper=True)
  return out
 def press(self,q,mask):
  remaining=q.sum(0)-q;values=self.raw_press(q)
  values/=torch.sqrt((remaining/max(len(q)-1,1)).clamp_min(EPS))
  result=project(values.clamp_min(EPS).square(),mask)
  invalid=(mask&(remaining<=EPS)).any(1)
  result[invalid]=project(mask[invalid].to(DTYPE),mask[invalid])
  return result

def make_ridge(gram,loo,rank_multiplier=64):
 n=len(gram);cap=rank_budget(n,rank_multiplier)
 if cap==n:
  obj=Ridge(gram,loo)
  obj.diagnostics=dict(solver='exact',size=n,rank=n,rank_cap=cap,residual_trace=0.,relative_residual_trace=0.,reason='full_rank_budget')
  return obj
 return NystromRidge(gram,cap,loo)

