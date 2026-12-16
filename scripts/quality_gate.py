#!/usr/bin/env python
"""RVCMac quality metrics (SPEC_030 6.2): compare two sets of offline harness outputs.

How to run, from the repository root:
  export PYIN_CACHE=<dir>   # optional: F0 (pyin) cache, speeds up repeated runs
  venv/bin/python -I scripts/quality_gate.py --root . --a cpu --b ane-gpu \\
      --adir reports/<set>/seed-1/cpu --bdir reports/<set>/seed-1/ane-gpu --out <dir> [--jobs 6]

Dependencies: the project venv (`venv/`, see converter/requirements.txt): numpy, scipy, librosa, soundfile.
Keep `-I`: it stops the script directory from shadowing standard modules.

Input:
  <root>/TestAudio/<name>.wav                    source files, mono 48 kHz
  <adir>/<name>/output.wav, <bdir>/<name>/output.wav   rvcmac-harness output for each source file
  --a and --b are labels. Compare modes (cpu vs ane-gpu), or a candidate against a baseline.
  --block-ms/--b-block-ms and --pitch are verified against the runs' metrics.json (report.config):
  a mismatch aborts, because the boundary grid, the expected length and the F0 ratio come from them.

Output:
  <out>/results.json   per-file metrics, the decision below, `passed`, and `perf` (see below).
                       Each mode also carries `artifacts` — descriptive proxies (HNR, spectral
                       flatness, crest, HF comb, clipping, diction HF ratio); NOT decision metrics.
  stdout               PASS or FAIL, then one line per decision metric, then one PERF line per mode

Performance (block_total_ms p99, read from <dir>/<name>/blocks.csv when present):
  max-of-file   p99 per (file, run), maximum over them. With n = 160..280 blocks the p99 of
                one file sits between its 2nd and 5th worst block: the maximum over 20 such
                estimates is noisy, which is how stage A passed offline at 39.1 and failed live at 40.6.
  pooled        p99 over all blocks of all runs: one estimate on the whole sample.
  Both are printed with their n; neither changes `passed` (the p99 budget is applied by hand).
  --apool/--bpool take comma-separated run dirs to pool more runs into the perf sample
  (default: --adir/--bdir). Quality metrics always use --adir/--bdir only.

Thresholds for regression checks are in docs/BENCHMARKS.md ("Пороги качества"). They use this script's
per-file values. The rule below is the older mode comparison rule and is not those thresholds.

PRE-REGISTERED COMPARISON RULE (fixed before looking at results, applied uniformly):
  d_i = A - B per file (A = tested mode, positive = A worse).
  margin = max(0.25 * SD_between_files(B), FLOOR[metric]); SD with ddof=1.
  One-sided metric PASS: mean(d) + t(0.95, n-1)*SE(d) <= margin AND no file with d_i > 3*margin.
  Two-sided metric (gain_db) PASS: |mean(d)| + t*SE <= margin AND no file with |d_i| > 3*margin.
  Verdict = PASS iff every decision metric passes. Mel pair distance has no direction: info only.
Definitions are in the functions below and are printed by the report.
"""
import argparse, csv, json, os, sys, warnings, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf, librosa, scipy
from scipy.signal import correlate, resample_poly
from scipy.stats import t as student_t
from numpy.lib.stride_tricks import sliding_window_view as swv
warnings.filterwarnings('ignore')

SR=48000; BLOCK=4800; EPS=1e-12
KS=(8,12,20); K=12; AMP_FLOOR=1e-3; REFRACT=240; BOUND_W=8; JUMP_K=10
ENV_HOP=48; ENV_SMOOTH=240; LAG_RANGE=(-100,800)
FRAME=960; HOP=480; ACTIVE_DB=-60.0; GAP_OUT_DB=-70.0; GAP_IN_DB=-50.0; GAP_MIN=3
F0_HOP16=160; F0_FRAME=1024; FMIN=librosa.note_to_hz('C2'); FMAX=librosa.note_to_hz('C6'); PYIN_RES=0.1
MEL=dict(sr=SR,n_fft=2048,hop_length=HOP,n_mels=80,power=2.0)

def db(p): return 10*np.log10(np.maximum(p,EPS))

def load(p):
    x,sr=sf.read(p,dtype='float64',always_2d=False)
    if x.ndim>1: x=x.mean(1)
    assert sr==SR,(p,sr); return x

def local_sigma(e):
    """Robust local background of e: median over 20 ms (960 samples), step 120, / 0.6745."""
    if len(e)<960: return np.full(len(e),np.median(e)/0.6745+EPS)
    w=swv(e,960)[::120]; m=np.median(w,axis=1)
    c=480+120*np.arange(len(m)); return np.interp(np.arange(len(e)),c,m)/0.6745+EPS

def clicks(x):
    """e[n]=|x[n]-2x[n-1]+x[n-2]|; event if e>K*sigma_local and e>AMP_FLOOR; merged within 5 ms. Returns events by K."""
    e=np.zeros_like(x); e[2:]=np.abs(x[2:]-2*x[1:-1]+x[:-2])
    s=local_sigma(e); r=e/s; res={}
    for k in KS:
        idx=np.where((r>k)&(e>AMP_FLOOR))[0]; ev=[]
        if len(idx):
            cur=[idx[0]]
            for i in idx[1:]:
                if i-cur[-1]<=REFRACT: cur.append(i)
                else: ev.append(cur); cur=[i]
            ev.append(cur)
        res[k]=[(int(c[int(np.argmax(r[c]))]),float(r[c].max()),float(e[c].max())) for c in ev]
    return res

def boundary(x,offset=0,block=None):
    """Jump ratio at positions offset+k*block: |x[b]-x[b-1]| / median(|diff|, b+-240 excl. +-4), amp floor 1e-3.
    block defaults to BLOCK (100 ms); pass the actual block size for other configurations."""
    block=BLOCK if block is None else block
    d=np.abs(np.diff(x,prepend=x[0])); pos=np.arange(block+offset,len(x)-300,block); r=[]
    for b in pos:
        win=np.r_[d[b-240:b-4],d[b+5:b+241]]; med=np.median(win)+EPS
        r.append(d[b]/med if d[b]>=AMP_FLOOR else 0.0)
    return pos,np.array(r)

def env(x):
    a=np.convolve(np.abs(x),np.ones(ENV_SMOOTH)/ENV_SMOOTH,'same')[::ENV_HOP]; return a
def best_lag(a,b,lo,hi):
    """Lag (env hops) maximizing normalized xcorr of b relative to a (b delayed by lag)."""
    n=min(len(a),len(b)); a=a[:n]-a[:n].mean(); b=b[:n]-b[:n].mean()
    c=correlate(b,a,'full',method='fft'); L=np.arange(-n+1,n); m=(L>=lo)&(L<=hi)
    c=c[m]; L=L[m]; i=int(np.argmax(c)); return int(L[i]),float(c[i]/(np.sqrt((a*a).sum()*(b*b).sum())+EPS))

def windowed_lag(ein,eout,lag):
    """Local lag in 3 s windows (step 1 s), search +-50 ms around global; keeps windows with r>=0.3."""
    w=int(3*SR/ENV_HOP); st=int(SR/ENV_HOP); lags=[]; ts=[]
    n=min(len(ein),len(eout)-lag)
    for s in range(0,max(1,n-w),st):
        a=ein[s:s+w]
        if a.std()<1e-5: continue
        l,c=best_lag(a,eout[s:s+w+lag+50*2][:],lag-50,lag+50)
        if c>=0.3: lags.append(l); ts.append(s*ENV_HOP/SR)
    return np.array(lags),np.array(ts)

def frames_rms(x):
    x=np.pad(x,FRAME//2); w=swv(x,FRAME)[::HOP]; return np.sqrt((w*w).mean(1))

CACHE=os.environ.get('PYIN_CACHE')
# every parameter that changes the F0 track belongs in the key, or a changed constant or an
# upgraded librosa silently answers from a stale cache
_PYIN_KEY=repr((F0_FRAME,F0_HOP16,PYIN_RES,16000,True,librosa.__version__,scipy.__version__)).encode()
def pyin(x,lo,hi):
    if CACHE:
        k=hashlib.sha1(x.tobytes()+repr((lo,hi)).encode()+_PYIN_KEY).hexdigest(); p=f'{CACHE}/{k}.npz'
        if os.path.exists(p):
            z=np.load(p); return z['f'],z['v']
        os.makedirs(CACHE,exist_ok=True)
        f,v=_pyin(x,lo,hi); tmp=f'{p}.{os.getpid()}.tmp.npz'; np.savez(tmp,f=f,v=v); os.replace(tmp,p); return f,v
    return _pyin(x,lo,hi)
def _pyin(x,lo,hi):
    y=resample_poly(x,1,3)
    f,v,_=librosa.pyin(y,fmin=lo,fmax=hi,sr=16000,frame_length=F0_FRAME,hop_length=F0_HOP16,resolution=PYIN_RES,center=True)
    return f,v.astype(bool)

def f0_common_lag(fi,vi,fouts,ratio=2.0):
    """Per-file F0 alignment, same for both modes: lag in 0..200 ms (10 ms step) minimising the mean over modes of median|e|."""
    best=None
    for lag in range(0,21):
        v=[]
        for fo,vo in fouts:
            n=min(len(fi),len(fo)-lag); k=vi[:n]&vo[lag:lag+n]
            v.append(np.median(np.abs(1200*np.log2(fo[lag:lag+n][k]/(ratio*fi[:n][k])))) if k.sum()>=20 else 1e9)
        c=float(np.mean(v))
        if best is None or c<best[0]: best=(c,lag)
    return best[1]

def melspec(x):
    S=librosa.feature.melspectrogram(y=x.astype(np.float32),center=True,**MEL)
    return 10*np.log10(np.maximum(S,1e-10))

# Descriptive artifact proxies (quality batch task 4, PLAN_CONTEXT §8). NOT decision
# metrics: no pre-registered thresholds (one stage, nothing to calibrate against).
# Timbre itself needs a speaker-embedding metric (P2 backlog); until then timbre is
# confirmed only by blind A/B listening.
ART_NFFT=2048; HF_LO=4000.0; HF_HI=16000.0; CLIP_LVL=0.999

def hnr_frames(x,mask):
    """Median HNR (dB) over masked frames: autocorrelation peak at lags 48..480
    (100..1000 Hz at 48 kHz) on 20 ms frames / 10 ms hop, HNR = 10*log10(r/(1-r)).
    r clipped at 0.9999 (~40 dB ceiling)."""
    xp=np.pad(x,FRAME//2)
    if len(xp)<FRAME: return None
    W=swv(xp,FRAME)[::HOP]
    F=np.fft.rfft(W,ART_NFFT,axis=1)
    ac=np.fft.irfft(F*np.conj(F),axis=1)
    r=np.clip((ac[:,48:481]/(ac[:,0]+EPS)[:,None]).max(1),0,0.9999)
    h=10*np.log10(r/(1-r)+EPS)
    n=min(len(h),len(mask)); a=mask[:n]
    return float(np.median(h[:n][a])) if a.any() else None

def hf_comb(B,act,bf):
    """Comb proxy on a band power matrix: fraction of active frames with >= 3 narrow
    peaks > band median + 10 dB and regular spacing (std/mean of gaps < 0.25), plus the
    median max/mean band power (dB). Natural voiced harmonics also form regular combs —
    always read the output value against the input control column."""
    med=np.median(B,axis=0)+EPS
    Pk=B>10*med
    loc=np.zeros_like(Pk); loc[1:-1]=Pk[1:-1]&(B[1:-1]>=B[:-2])&(B[1:-1]>=B[2:])
    comb=0; crest=[]
    for j in range(B.shape[1]):
        if not act[j]: continue
        crest.append(10*np.log10(B[:,j].max()/(B[:,j].mean()+EPS)+EPS))
        idx=np.where(loc[:,j])[0]
        if len(idx)>=3:
            sp=np.diff(bf[idx])
            if sp.mean()>0 and sp.std()/sp.mean()<0.25: comb+=1
    return comb/max(1,int(act.sum())), float(np.median(crest)) if crest else None

def artifact_proxies(x,al_x,P_in,band,freqs,active,vi,gain_db,n_in):
    """Per-output descriptive diagnostics. Spectral proxies on the lag-aligned signal
    al_x; crest/peak on al_x trimmed to the input length (leading latency silence and
    trailing zeros excluded); clipping on the raw output (post-SOLA, whole file):
      crest_factor / peak_dbfs       aligned, trimmed to input length;
      clip_frac / clip_runs_ge3      raw output, |x| >= 0.999, runs >= 3;
      hnr_db / hnr_voiced_db         median HNR over active frames / over frames where
                                     the INPUT is voiced (unvoiced consonants excluded);
      spectral_flatness_db           median librosa flatness over active frames, dB;
      hf_comb_frac / hf_crest_db     «metallic» proxy on 4..16 kHz (see hf_comb);
      hf_comb_frac_in / hf_crest_db_in  the SAME proxy on the input — control column:
                                     natural harmonics also comb, judge out against in;
      diction_hf_db / diction_hf_median_db  HF (4..16 kHz) energy ratio out/in on frames
                                     where the INPUT is unvoiced and active, minus the
                                     broadband gain_db (compensates output gain);
                                     ~0 dB = preserved, negative = lost;
      diction_hf_raw_db              the same aggregate ratio WITHOUT gain compensation
                                     (the literal out/in HF preservation);
      diction_frames                 n. Sensitive to lag drift within the 42 ms STFT
                                     window (see lag_span_ms).
    """
    out={}
    t=al_x[:min(len(al_x),n_in)]
    peak=float(np.abs(t).max()); rms=float(np.sqrt((t**2).mean()))
    out['crest_factor']=peak/max(rms,EPS); out['peak_dbfs']=20*np.log10(max(peak,EPS))
    clipped=np.abs(x)>=CLIP_LVL
    out['clip_frac']=float(clipped.mean())
    d=np.diff(np.r_[False,clipped,False].astype(int))
    out['clip_runs_ge3']=int(((np.where(d==-1)[0]-np.where(d==1)[0])>=3).sum())
    out['hnr_db']=hnr_frames(al_x,active)
    n=min(len(vi),len(active))
    out['hnr_voiced_db']=hnr_frames(al_x,vi[:n]&active[:n])
    P_o=np.abs(librosa.stft(al_x.astype(np.float32),n_fft=ART_NFFT,hop_length=HOP))**2
    L=min(P_o.shape[1],P_in.shape[1],len(active)); act=active[:L]
    sf=librosa.feature.spectral_flatness(y=al_x.astype(np.float32),n_fft=ART_NFFT,hop_length=HOP)[0]
    n=min(len(sf),L); a=act[:n]
    out['spectral_flatness_db']=float(10*np.log10(np.median(sf[:n][a])+EPS)) if a.any() else None
    Bo=P_o[band][:,:L]; Bi=P_in[band][:,:L]; bf=freqs[band]
    out['hf_comb_frac'],out['hf_crest_db']=hf_comb(Bo,act,bf)
    out['hf_comb_frac_in'],out['hf_crest_db_in']=hf_comb(Bi,act,bf)
    unv=(~vi[:L])&act
    out['diction_frames']=int(unv.sum())
    if unv.any():
        eo=Bo[:,unv].sum(0); ei=Bi[:,unv].sum(0)
        out['diction_hf_raw_db']=float(10*np.log10((eo.sum()+EPS)/(ei.sum()+EPS)))
        out['diction_hf_db']=float(out['diction_hf_raw_db']-gain_db)
        out['diction_hf_median_db']=float(np.median(10*np.log10((eo+EPS)/(ei+EPS))-gain_db))
    else:
        out['diction_hf_raw_db']=None; out['diction_hf_db']=None; out['diction_hf_median_db']=None
    return out

def one(arg):
    root,a,b,name,cache,adir,bdir,block_ms,b_block_ms,pitch=arg
    blk_a=int(block_ms)*48   # samples per block at SR=48000
    blk_b=int(b_block_ms)*48
    ratio=2**(float(pitch)/12)   # the converter's pitch shift, as an F0 ratio
    inp=load(f'{root}/TestAudio/{name}.wav'); ein=env(inp)
    c_path=f'{cache}/{name}.npz'
    res={'name':name,'in_len':len(inp),'block_ms':int(block_ms),'b_block_ms':int(b_block_ms),'pitch':float(pitch),'modes':{}}
    # control
    ci=clicks(inp); pos_in,rb_in=boundary(inp,block=blk_a)
    res['input']={'clicks':len(ci[K]),'clicks_K':{str(k):len(v) for k,v in ci.items()},'bound_clicks':int(sum(any(abs(e[0]-p)<=BOUND_W for p in pos_in) for e in ci[K])),'bound_jumps':int((rb_in>=JUMP_K).sum()),'rms_db':float(db((inp**2).mean())),'dur_s':len(inp)/SR}
    if blk_b!=blk_a:
        pos_in_b,rb_in_b=boundary(inp,block=blk_b)
        res['input']['bound_clicks_b']=int(sum(any(abs(e[0]-p)<=BOUND_W for p in pos_in_b) for e in ci[K]))
        res['input']['bound_jumps_b']=int((rb_in_b>=JUMP_K).sum())
    f_in,v_in=pyin(inp,FMIN,FMAX); rms_in=frames_rms(inp); active=db(rms_in**2)>=ACTIVE_DB
    res['input']['active_frac']=float(active.mean()); res['input']['active_db']=float(db((rms_in[active]**2).mean()))
    # expected output length: one block per block_ms of input (block16 = block_ms*16 samples at 16 kHz)
    nframes=len(inp)*16000//SR
    expected={a:(nframes//(int(block_ms)*16)-1)*blk_a, b:(nframes//(int(b_block_ms)*16)-1)*blk_b}
    al={}; mels={}; outs={}
    S_in=melspec(inp)
    P_in=np.abs(librosa.stft(inp.astype(np.float32),n_fft=ART_NFFT,hop_length=HOP))**2
    art_freqs=librosa.fft_frequencies(sr=SR,n_fft=ART_NFFT)
    art_band=(art_freqs>=HF_LO)&(art_freqs<=HF_HI)
    raw={m:load(f'{root}/{d}/{name}/output.wav') for m,d in ((a,adir),(b,bdir))}
    pf={m:pyin(raw[m],ratio*FMIN,ratio*FMAX) for m in (a,b)}
    f0_lag=f0_common_lag(f_in,v_in,[pf[a],pf[b]],ratio); res['f0_lag_ms']=f0_lag*10
    for m in (a,b):
        blk=blk_a if m==a else blk_b
        x=raw[m]; outs[m]=x
        ex=env(x); lag,conf=best_lag(ein,ex,LAG_RANGE[0],LAG_RANGE[1]); lag_s=max(0,lag*ENV_HOP)
        lags,ts=windowed_lag(ein,ex,lag)
        c=clicks(x); pos,rb=boundary(x,block=blk); posm,rbm=boundary(x,offset=blk//2,block=blk)
        al_x=x[lag_s:]; n=min(len(al_x),len(inp)); al[m]=al_x
        r=frames_rms(al_x); N=min(len(r),len(active)); act=active[:N]; r=r[:N]; rdb=db(r[act]**2)
        ga=(db(r**2)<GAP_OUT_DB)&(db(rms_in[:N]**2)>GAP_IN_DB)
        gaps=[]; i=0
        while i<N:
            if ga[i]:
                j=i
                while j<N and ga[j]: j+=1
                if j-i>=GAP_MIN: gaps.append((i*HOP/SR,(j-i)*HOP/SR*1000))
                i=j
            else: i+=1
        f_o,v_o=pf[m][0][f0_lag:],pf[m][1][f0_lag:]
        M=min(len(f_in),len(f_o)); fi,vi,fo,vo=f_in[:M],v_in[:M],f_o[:M],v_o[:M]
        both=vi&vo&np.isfinite(fi)&np.isfinite(fo)
        err=np.full(M,np.nan); err[both]=1200*np.log2(fo[both]/(ratio*fi[both]))
        d=np.diff(err); de=d[np.isfinite(d)]
        w=np.full(M,np.nan); w[both]=err[both]-1200*np.round(err[both]/1200)   # octave-folded error, cents
        dw=np.diff(w); dw=dw[np.isfinite(dw)]; dw=dw-1200*np.round(dw/1200)
        co=np.full(M,np.nan); co[both]=1200*np.log2(fo[both]); dco=np.diff(co); dco=dco[np.isfinite(dco)]
        A=act[:min(M,N)]; miss=float(((vi[:len(A)]!=vo[:len(A)])&A).sum()/max(1,A.sum()))
        # worst F0 windows (1 s, step 100 ms)
        wins=[]
        for s in range(0,M-100,10):
            e=err[s:s+100]; g=np.isfinite(e)
            if g.sum()>=20: wins.append((s*0.01,float(np.abs(e[g]).mean()),int(g.sum())))
        wins.sort(key=lambda z:-z[1])
        fr=np.where(both)[0]; worstf=sorted(((int(i),float(err[i])) for i in fr),key=lambda z:-abs(z[1]))[:5]
        mels[m]=melspec(al_x)
        L=min(mels[m].shape[1],S_in.shape[1],len(active)); act2=active[:L]
        res['modes'][m]={'out_len':len(x),'expected_len':expected[m],'len_err':len(x)-expected[m],'lag_ms':lag_s/48,'lag_conf':conf,
          'lag_win_n':len(lags),'lag_span_ms':float((lags.max()-lags.min())) if len(lags) else None,'lag_std_ms':float(lags.std()) if len(lags) else None,
          'gaps':gaps,'f0_lag_ms':f0_lag*10,
          'clicks':len(c[K]),'clicks_K':{str(k):len(v) for k,v in c.items()},
          'bound_clicks':int(sum(any(abs(e[0]-p)<=BOUND_W for p in pos) for e in c[K])),
          'bound_jumps':int((rb>=JUMP_K).sum()),'mid_jumps':int((rbm>=JUMP_K).sum()),'bound_jump_max':float(rb.max() if len(rb) else 0),
          'top_clicks':sorted([{'t':e[0]/SR,'ratio':e[1],'amp':e[2],'at_boundary':any(abs(e[0]-p)<=BOUND_W for p in pos)} for e in c[K]],key=lambda z:-z['ratio'])[:8],
          'rms_active_db':float(db((r[act]**2).mean())) if act.any() else None,'rms_active_frames':int(act.sum()),'gain_db':float(db((r[act]**2).mean())-db((rms_in[:N][act]**2).mean())) if act.any() else None,
          'f0_frames':int(both.sum()),'f0_mae':float(np.abs(err[both]).mean()) if both.any() else None,'f0_median_abs':float(np.median(np.abs(err[both]))) if both.any() else None,'f0_gt50':float((np.abs(err[both])>50).mean()) if both.any() else None,'f0_octave':float((np.abs(err[both])>600).mean()) if both.any() else None,
          'f0_wrap_mae':float(np.abs(w[both]).mean()) if both.any() else None,'f0_wrap_gt50':float((np.abs(w[both])>50).mean()) if both.any() else None,'f0_wrap_median':float(np.median(np.abs(w[both]))) if both.any() else None,'f0_bias':float(np.median(w[both])) if both.any() else None,'jitter_wrap':float(dw.std()) if len(dw) else None,'jitter_wrap_robust':float(1.4826*np.median(np.abs(dw))) if len(dw) else None,'jitter_err':float(de.std()) if len(de) else None,'jitter_err_robust':float(1.4826*np.median(np.abs(de))) if len(de) else None,'jitter_out':float(dco.std()) if len(dco) else None,
          'voiced_mismatch':miss,'voiced_in_frac':float(vi.mean()),'voiced_out_frac':float(vo.mean()),
          'worst_f0_win':wins[:3],'worst_f0_frames':[(i*0.01,e) for i,e in worstf],
          'mel_to_input_active':float(np.abs(mels[m][:,:L]-S_in[:,:L])[:,act2].mean()),'mel_to_input_all':float(np.abs(mels[m][:,:L]-S_in[:,:L]).mean())}
        res['modes'][m]['artifacts']=artifact_proxies(x,al_x,P_in,art_band,art_freqs,active,v_in,
                                                      res['modes'][m]['gain_db'] or 0.0,len(inp))
    # pair mel + pair lag
    L=min(mels[a].shape[1],mels[b].shape[1],len(active)); act=active[:L]; D=np.abs(mels[a][:,:L]-mels[b][:,:L])
    res['pair']={'mel_active':float(D[:,act].mean()),'mel_all':float(D.mean()),'worst_mel_s':float(np.where(act)[0][int(np.argmax(D[:,act].mean(0)))]*0.01) if act.any() else None,
      'lag_a_minus_b_ms':(res['modes'][a]['lag_ms']-res['modes'][b]['lag_ms'])}
    ea,eb=env(outs[a]),env(outs[b]); res['pair']['env_lag_a_vs_b_ms'],res['pair']['env_lag_conf']=best_lag(eb,ea,-100,100)
    return res

def perf(dirs, names):
    """block_total_ms p99 over every row with a finite value (the rows the stage gates used)."""
    runs=[]; pool=[]
    for d in dirs:
        for name in names:
            f=f'{d}/{name}/blocks.csv'
            if not os.path.exists(f): continue
            with open(f) as fh:
                x=[]; bad=0
                for r in csv.DictReader(fh):
                    try: v=float(r['block_total_ms'])
                    except (KeyError,TypeError,ValueError): bad+=1; continue
                    if np.isfinite(v): x.append(v)
                    else: bad+=1
            if bad: print(f"PERF {d}/{name}: {bad} rows without a finite block_total_ms skipped")
            if not x: continue
            runs.append(dict(name=name,dir=d,n=len(x),p99=float(np.percentile(x,99)))); pool+=x
    if not pool: return None
    return dict(max_file_p99=max(r['p99'] for r in runs),runs=len(runs),n_per_run_min=min(r['n'] for r in runs),
                n_per_run_max=max(r['n'] for r in runs),pooled_p99=float(np.percentile(pool,99)),n_pooled=len(pool),per_run=runs)

# metric: (key getter, floor, two_sided)
DECISION=[('clicks',lambda m:m['clicks'],1.0,False),('bound_clicks',lambda m:m['bound_clicks'],1.0,False),('bound_jumps',lambda m:m['bound_jumps'],1.0,False),
 ('len_err_abs',lambda m:abs(m['len_err']),1.0,False),('gaps',lambda m:len(m['gaps']),1.0,False),('lag_span_ms',lambda m:float('nan') if m['lag_span_ms'] is None else m['lag_span_ms'],2.0,False),
 ('gain_db',lambda m:m['gain_db'],0.5,True),
 ('f0_mae',lambda m:m['f0_mae'],5.0,False),('f0_gt50',lambda m:m['f0_gt50'],0.005,False),('jitter_err',lambda m:m['jitter_err'],5.0,False),('voiced_mismatch',lambda m:m['voiced_mismatch'],0.01,False)]

def decide(results,a,b):
    n=len(results); tq=float(student_t.ppf(.95,n-1)); out=[]; allpass=True
    for key,g,fl,two in DECISION:
        A=np.array([g(r['modes'][a]) for r in results],float); B=np.array([g(r['modes'][b]) for r in results],float); d=A-B
        margin=max(.25*B.std(ddof=1),fl); se=d.std(ddof=1)/np.sqrt(n); ub=d.mean()+tq*se
        if two: stat=abs(d.mean())+tq*se; ok=stat<=margin and np.abs(d).max()<=3*margin; viol=[(r['name'],float(x)) for r,x in zip(results,d) if abs(x)>3*margin]
        else: stat=ub; ok=stat<=margin and d.max()<=3*margin; viol=[(r['name'],float(x)) for r,x in zip(results,d) if x>3*margin]
        allpass&=ok; out.append(dict(metric=key,mean_A=float(A.mean()),mean_B=float(B.mean()),mean_d=float(d.mean()),sd_d=float(d.std(ddof=1)),stat=float(stat),margin=float(margin),sd_B=float(B.std(ddof=1)),max_d=float(d.max()),min_d=float(d.min()),ok=bool(ok),single_file_violations=viol,two_sided=two,per_file_d=[float(x) for x in d]))
    return out,allpass

CONFIG_KEYS=('blockMs','extraMs','crossfadeMs','compute','pitch','indexRatio','protect','gateDB','inputRate','outputRate','realtimePacing','warmupBlocks')

def run_config(d,name):
    """The harness config a run dir was produced with (its metrics.json), or None when absent."""
    try:
        with open(f'{d}/{name}/metrics.json') as fh: return json.load(fh)['report']['config']
    except (OSError,KeyError,TypeError,ValueError): return None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--a',default='cpu'); p.add_argument('--b',default='ane-gpu'); p.add_argument('--out',required=True); p.add_argument('--jobs',type=int,default=4); p.add_argument('--adir',required=True); p.add_argument('--bdir',required=True); p.add_argument('--block-ms',type=int,default=100,help='block size of mode A outputs; sets its boundary grid and expected length (default 100)'); p.add_argument('--b-block-ms',type=int,default=None,help='block size of mode B outputs (default: same as --block-ms)')
    p.add_argument('--pitch',type=float,default=12.0,help='pitch shift of the outputs in semitones (default 12); the F0 metrics compare the output against the input raised by it')
    p.add_argument('--apool',default=None,help='comma-separated run dirs pooled for the p99 of mode A (default: --adir)')
    p.add_argument('--bpool',default=None,help='comma-separated run dirs pooled for the p99 of mode B (default: --bdir)'); o=p.parse_args()
    bms=o.b_block_ms if o.b_block_ms is not None else o.block_ms
    os.makedirs(o.out,exist_ok=True); names=sorted(f[:-4] for f in os.listdir(f'{o.root}/TestAudio') if f.endswith('.wav'))
    # The boundary grid, the expected length and the F0 ratio are derived from --block-ms/--pitch.
    # A run made with other settings would be measured on the wrong grid, so refuse instead of
    # reporting numbers that look fine (a b50 run analysed as b100 gives len_err on every file).
    cfgs={}
    for label,d,bm in ((o.a,o.adir,o.block_ms),(o.b,o.bdir,bms)):
        c=run_config(d,names[0])
        if c is None: print(f'NOTE: {label}: no metrics.json under {d}; --block-ms/--pitch not verified'); continue
        cfgs[label]=c
        if int(c['blockMs'])!=int(bm): sys.exit(f'ERROR: {label} runs are blockMs {c["blockMs"]}, not {bm}: the boundary grid and the expected length would be wrong')
        if abs(float(c['pitch'])-float(o.pitch))>1e-6: sys.exit(f'ERROR: {label} runs are pitch {c["pitch"]}, not {o.pitch}: every F0 metric would be wrong')
    for label,d,bm in ((o.a,o.apool or o.adir,o.block_ms),(o.b,o.bpool or o.bdir,bms)):
        for x in [y for y in d.split(',') if y]:
            c=run_config(x,names[0])
            if c is not None and int(c['blockMs'])!=int(bm): print(f'NOTE: pool {x} is blockMs {c["blockMs"]}, not {bm}: its p99 mixes block sizes')
    with ProcessPoolExecutor(o.jobs) as ex: res=list(ex.map(one,[(o.root,o.a,o.b,n,o.out,o.adir,o.bdir,o.block_ms,bms,o.pitch) for n in names]))
    dec,ok=decide(res,o.a,o.b)
    cross=bms!=o.block_ms; differs=[]
    if len(cfgs)==2: differs=[k for k in CONFIG_KEYS if cfgs[o.a].get(k)!=cfgs[o.b].get(k)]
    if differs: cross=True
    pf={m:perf([x for x in d.split(',') if x],names) for m,d in ((o.a,o.apool or o.adir),(o.b,o.bpool or o.bdir))}
    json.dump(dict(results=res,decision=dec,passed=bool(ok),cross_config=cross,config_differs=differs,pitch=o.pitch,perf=pf),open(f'{o.out}/results.json','w'),indent=1)
    print('PASS' if ok else 'FAIL')
    if cross: print('NOTE: cross-config comparison ('+', '.join(differs or ['block size'])+') — the difference verdict is NOT a gate; use absolute per-file thresholds')
    for d in dec: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in d.items() if k!='per_file_d'})
    for m,v in pf.items():
        if v is None: print(f'PERF {m}: no blocks.csv with a finite block_total_ms under the run dirs'); continue
        print(f"PERF {m}: max-of-file p99 {v['max_file_p99']:.3f} ms (n per run {v['n_per_run_min']}..{v['n_per_run_max']}, {v['runs']} runs), "
              f"pooled p99 {v['pooled_p99']:.3f} ms (n = {v['n_pooled']})")
if __name__=='__main__': main()
