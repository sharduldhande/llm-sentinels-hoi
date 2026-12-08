"""Generate research figures from aggregate MIMIC-IV evaluation outputs only.
Run: python generate_figures.py --root . --out figures
Dependencies: numpy, pandas, matplotlib. No LLM or patient-level inputs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter, MaxNLocator

MEM = ['full_history','sliding_window','mem0','letta','optmem']
ALL = MEM + ['logistic_regression']
CLIN = ALL + ['partial_sofa_lab']
LABEL = dict(zip(CLIN,['Full History','Sliding Window','Mem0','Letta','OptMem','Logistic regression','Partial SOFA']))
COLOR = dict(zip(CLIN,['#666666','#0072B2','#009E73','#D55E00','#CC79A7','#202020','#B18A27']))
CONDS = ['identical_input','reformatted','repeated']
COND_LABEL = ['Identical input','Reformatted','Repeated observations']
COND_COLOR = ['#777777','#0072B2','#D55E00']
STRATA = ['all_pairs','stable_10pct','stable_20pct']
STRATA_LABEL = ['All matched pairs','Stable labs (10%)','Stable labs (20%)']
STRATA_COLOR = ['#777777','#0072B2','#009E73']
METRICS = ['auroc','auprc_average_precision']
MLABEL = ['AUROC','AUPRC (average precision)']
SOURCE = {
 'cohorts':('bootstrap','bootstrap_cohorts.csv'),
 'performance':('bootstrap','performance_ci.csv'),
 'paired':('bootstrap','paired_performance_differences.csv'),
 'subgroup':('bootstrap','subgroup_performance_ci.csv'),
 'stability':('bootstrap','stability_ci.csv'),
 'excess':('bootstrap','stability_excess_ci.csv'),
 'original':('original','model_comparison.csv'),
 'global':('stability','global_matched_model_comparison.csv'),
 'coverage':('stability','prediction_coverage.csv'),
 'temporal':('temporal','temporal_stability_ci.csv'),
 'strata':('temporal','temporal_strata_coverage.csv'),
}


def configure():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
        'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':False,'figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,
        'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,
        'axes.titleweight':'semibold','figure.dpi':120})


def one(df, **keys):
    mask = pd.Series(True,index=df.index)
    for k,v in keys.items():
        mask &= df[k].eq(v) if v is not None else df[k].isna()
    rows=df.loc[mask]
    if len(rows)!=1:
        raise ValueError(f'Expected exactly one row for {keys}; got {len(rows)}')
    return rows.iloc[0]


def require_finite(row, *cols):
    for c in cols:
        if not np.isfinite(float(row[c])):
            raise ValueError(f'Nonfinite required value: {c} in {row.to_dict()}')


def select_model(df, model, metric, cohort):
    return one(df,cohort=cohort,model=model,metric=metric,
               input_variant='original' if model in MEM else 'not_applicable',
               repeat_index=1 if model in MEM else 0)


def check_count(row, cohort, columns=('n_days','positives')):
    for c in columns:
        if int(row[c])!=int(cohort[c]):
            raise ValueError(f'Cohort mismatch for {c}: {row[c]} versus {cohort[c]}')


def ci(ax, row, y, color, scale=1, marker='o'):
    require_finite(row,'estimate')
    v=float(row.estimate)*scale
    l=float(row.ci_lower)*scale; h=float(row.ci_upper)*scale
    # Suppressed intervals remain absent, never zero. A percentile interval need
    # not contain the observed estimate, so draw it independently of the point.
    if np.isfinite(l) and np.isfinite(h):
        if l>h: raise ValueError('Reversed confidence interval')
        ax.hlines(y,l,h,color=color,lw=1.7,zorder=2)
        ax.plot([l,h],[y,y],linestyle='None',marker='|',ms=7,color=color,zorder=2)
    elif np.isfinite(l) or np.isfinite(h):
        raise ValueError('Only one interval endpoint present')
    ax.plot(v,y,marker=marker,ms=5.5,ls='None',color=color,zorder=3)


def axis_forest(ax, labels, xlabel, ref=None):
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_ylim(len(labels)-.45,-.55)
    ax.set_xlabel(xlabel)
    ax.grid(axis='x',alpha=.19,zorder=0)
    if ref is not None: ax.axvline(ref,ls='--',lw=1,color='#777777',zorder=1)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.xaxis.set_major_locator(MaxNLocator(5))


def legend_handles(labels, colors):
    return [Line2D([0],[0],marker='o',linestyle='-',color=c,label=l,lw=1.5,ms=5) for l,c in zip(labels,colors)]


def cohort_line(c):
    return f"{int(c.n_days):,} patient-days | {int(c.positives)} positive events | {int(c.n_patients):,} patients"


def group_forest(ax, df, models, group_col, groups, colors, metric, model_col='memory_model', threshold=None, scale=1, xlabel='', ref=None, marker_labels=None):
    offsets=np.linspace(-.25,.25,len(groups)) if len(groups)>1 else [0]
    for i,m in enumerate(models):
        for j,g in enumerate(groups):
            keys={model_col:m,group_col:g,'metric':metric,'threshold':threshold}
            r=one(df,**keys)
            ci(ax,r,i+offsets[j],colors[j],scale,marker=['o','s','^','D'][j%4])
    axis_forest(ax,[LABEL[m] for m in models],xlabel,ref)
    if marker_labels:
        ax.legend(handles=[Line2D([0],[0],marker=['o','s','^','D'][i%4],color=c,label=l,lw=1.3,ms=5) for i,(l,c) in enumerate(zip(marker_labels,colors))],loc='best',frameon=False)


class Generator:
    def __init__(self,args):
        self.args=args; self.out=args.out; self.out.mkdir(parents=True,exist_ok=True)
        self.data={}; self.sources={}; self.figures=[]
        dirs={k:getattr(args,k+'_dir') for k in ['bootstrap','original','stability','temporal']}
        # Require matching model identities before labeling aggregate figures.
        cfg_files={'bootstrap':'bootstrap_config.json','original':'evaluation_config.json',
                   'stability':'evaluation_config.json','temporal':'temporal_config.json'}
        identities=[]
        for k, filename in cfg_files.items():
            cfg_path=dirs[k]/filename
            cfg=json.loads(cfg_path.read_text(encoding='utf-8'))
            identities.append((cfg['llm_model'],cfg['model_digest']))
            self.sources[k+'_config']={'file':str(cfg_path),'sha256':hashlib.sha256(cfg_path.read_bytes()).hexdigest()}
        if len(set(identities)) != 1 or identities[0][0] != args.llm_model:
            raise ValueError('Figure inputs must use the same requested LLM and model identity.')
        for key,(directory,filename) in SOURCE.items():
            path=dirs[directory]/filename
            if not path.is_file(): raise FileNotFoundError(f'Required aggregate file missing: {path}')
            self.data[key]=pd.read_csv(path)
            self.sources[key]={'file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        self.coh={k:one(self.data['cohorts'],cohort=k) for k in ['original','global_stability','clinical_original','clinical_global_stability']}
        self.validate()

    def validate(self):
        orig=self.data['original']; glob=self.data['global']; perf=self.data['performance']
        for m in MEM:
            r=one(orig,memory_model=m,input_variant='original',repeat_index=1)
            check_count(r,self.coh['original'])
            for metric in METRICS:
                p=select_model(perf,m,metric,'original');check_count(p,self.coh['original'])
                if not np.isclose(r[metric],p.estimate,atol=1e-7,rtol=1e-6): raise ValueError(f'Original performance disagreement: {m}, {metric}')
            require_finite(r,'avg_prediction_input_tokens','avg_prediction_output_tokens','avg_memory_input_tokens','avg_memory_output_tokens','avg_total_llm_tokens')
            if not np.isclose(r.avg_prediction_input_tokens+r.avg_prediction_output_tokens+r.avg_memory_input_tokens+r.avg_memory_output_tokens,r.avg_total_llm_tokens,atol=.01): raise ValueError(f'Incomplete or inconsistent token accounting: {m}')
            for v,rep in [('original',1),('original',2),('reformatted',1),('repeated',1)]:
                r=one(glob,memory_model=m,input_variant=v,repeat_index=rep);check_count(r,self.coh['global_stability'])
                for metric in METRICS:
                    p=one(perf,cohort='global_stability',model=m,input_variant=v,repeat_index=rep,metric=metric)
                    check_count(p,self.coh['global_stability'])
                    if not np.isclose(r[metric],p.estimate,atol=1e-7,rtol=1e-6): raise ValueError(f'Global performance disagreement: {m}, {v}, {rep}, {metric}')
        for key in ['stability','excess']:
            for _,r in self.data[key].iterrows(): check_count(r,self.coh['global_stability'])
        for s in STRATA:
            count=one(self.data['strata'],cohort='matched',stratum=s)
            for m in MEM:
                for metric,t in [('mean_absolute_probability_change',None),('alert_switch_rate',.02)]:
                    r=one(self.data['temporal'],stratum=s,memory_model=m,metric=metric,threshold=t)
                    check_count(r,count,('n_pairs','n_patients'))

    def save(self, fig, stem, title, caption, keys):
        files=[]
        for ext in self.args.formats:
            path=self.out/f'{stem}.{ext}'
            fig.savefig(path,dpi=self.args.dpi,bbox_inches='tight',pad_inches=.12)
            files.append(path.name)
        plt.close(fig)
        self.figures.append({'figure':stem,'title':title,'caption':caption,'files':files,'sources':[self.sources[k]['file'] for k in keys]})
        print(f'Saved {stem}',flush=True)

    def pipeline(self):
        c=self.coh; cov=self.data['coverage']; elig=int(c['original'].eligible_days_before_matching)
        attempts=int(cov.attempted.sum()); successful=int(cov.successful.sum())
        per=one(cov,memory_model='full_history',input_variant='original',repeat_index=1)
        fig,ax=plt.subplots(figsize=(9,6.3));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        def node(x,y,w,h,text,fill='#F1F5F8',edge='#56748B',fs=10):
            ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.012',facecolor=fill,edgecolor=edge,lw=1.2))
            ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs)
        def arrow(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops={'arrowstyle':'-|>','color':'#777777','lw':1.1})
        node(.23,.85,.54,.11,f"MIMIC-IV cohort and chronological lab histories\n{int(c['original'].n_admissions):,} admissions | {int(c['original'].n_patients):,} patients | {int(per.attempted):,} cutoffs")
        node(.22,.68,.56,.10,'Original, reformatted and repeated histories\nOnly observations available by prediction cutoff')
        arrow(.5,.85,.5,.78)
        for i,m in enumerate(MEM):
            x=.025+i*.195; node(x,.49,.17,.105,LABEL[m],fill='#FFFFFF',edge=COLOR[m]);arrow(.5,.68,x+.085,.595);arrow(x+.085,.49,.5,.405)
        node(.18,.30,.64,.105,f'{self.args.llm_label}: next-24-hour infection risk\nThree representations + identical-input rerun\n{attempts:,} attempts | {successful:,} successful')
        node(.025,.10,.29,.13,f"Original matched\n{int(c['original'].n_days):,} days | {int(c['original'].positives)} events")
        node(.355,.10,.29,.13,f"Global stability matched\n{int(c['global_stability'].n_days):,} days | {int(c['global_stability'].positives)} events")
        node(.685,.10,.29,.13,f"Clinical-score matched\n{int(c['clinical_original'].n_days):,} days | {int(c['clinical_original'].positives)} events")
        for x in [.17,.5,.83]:arrow(.5,.30,x,.23)
        ax.text(.5,.02,f'{elig:,} eligible patient-days before matching; logistic regression and partial SOFA are separate comparators.',ha='center',fontsize=9,color='#555555')
        self.save(fig,'figure_01_pipeline','Study pipeline','Chronological laboratory histories are transformed by five memory architectures before prediction. The identical-input rerun reuses original contexts. Evaluation uses separate matched cohorts; the partial SOFA comparator is not full SOFA.',['cohorts','coverage'])

    def performance(self, clinical=False):
        key='clinical_original' if clinical else 'original'; c=self.coh[key]; models=CLIN if clinical else ALL
        fig,axs=plt.subplots(1,2,figsize=(10.3,4.3),layout='constrained',sharey=True)
        for j,(ax,metric) in enumerate(zip(axs,METRICS)):
            for i,m in enumerate(models):
                r=select_model(self.data['performance'],m,metric,key);check_count(r,c);ci(ax,r,i,COLOR[m])
            axis_forest(ax,[LABEL[m] for m in models],MLABEL[j],.5 if j==0 else c.prevalence)
            ax.set_title(('A  Discrimination','B  Rare-event performance')[j],loc='left')
            if j==1: ax.tick_params(labelleft=False); ax.set_xlim(left=0)
        fig.suptitle(('Clinical-score matched cohort' if clinical else 'Original predictive performance')+'\n'+cohort_line(c),fontsize=12)
        self.save(fig,'figure_s01_clinical_comparison' if clinical else 'figure_02_performance','Clinical-score comparison' if clinical else 'Predictive performance','Point estimates and 95% patient-cluster percentile bootstrap intervals. Dashed lines indicate AUROC 0.5 and observed infection prevalence for average precision. '+('Partial SOFA uses only creatinine and platelets; not a validated full clinical score. ' if clinical else '')+'Intervals are pointwise and conditional on existing predictions.',['performance','cohorts'])

    def efficiency(self):
        d=self.data['original']; c=self.coh['original']; fig,ax=plt.subplots(figsize=(7.6,4.2),layout='constrained')
        y=np.arange(len(MEM)); accum=np.zeros(len(MEM))
        for cols,label,color in [(['avg_prediction_input_tokens','avg_prediction_output_tokens'],'Prediction input + output','#0072B2'),(['avg_memory_input_tokens','avg_memory_output_tokens'],'Memory summarization input + output','#E69F00')]:
            vals=np.array([sum(one(d,memory_model=m,input_variant='original',repeat_index=1)[k] for k in cols) for m in MEM]);ax.barh(y,vals,left=accum,label=label,color=color,height=.6);accum+=vals
        for i,v in enumerate(accum):ax.text(v+9,i,f'{v:.1f}',va='center',fontsize=9)
        axis_forest(ax,[LABEL[m] for m in MEM],'Mean LLM tokens per patient-day');ax.set_xlim(0,max(accum)*1.22);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2)
        ax.set_title('Original memory and prediction token consumption\n'+cohort_line(c))
        self.save(fig,'figure_03_token_efficiency','Token efficiency','Mean prediction and memory-construction input/output LLM tokens on the original matched cohort. Embeddings, database operations and wall-clock overhead are excluded.',['original','cohorts'])

    def perturbation(self):
        fig,axs=plt.subplots(1,2,figsize=(11.2,4.6),layout='constrained')
        group_forest(axs[0],self.data['stability'],MEM,'condition',CONDS,COND_COLOR,'mean_absolute_score_change',scale=100,xlabel='Mean absolute change (percentage points)',marker_labels=COND_LABEL)
        group_forest(axs[1],self.data['stability'],MEM,'condition',CONDS,COND_COLOR,'alert_switch_rate',threshold=.02,scale=100,xlabel='Alert switch rate (%)')
        axs[0].set_title('A  Probability change',loc='left');axs[1].set_title('B  Alert switching (2% threshold)',loc='left');axs[1].tick_params(labelleft=False)
        for ax in axs:ax.set_xlim(left=0)
        fig.suptitle('Prediction stability under equivalent inputs\n'+cohort_line(self.coh['global_stability']),fontsize=12)
        self.save(fig,'figure_04_perturbation_stability','Prediction stability','Original predictions compared with same-seed identical-input reruns, reformatted histories, and repeated observations. Error bars are pointwise 95% patient-cluster intervals. Alerts use an exploratory 2% threshold, not a validated clinical cutoff.',['stability','cohorts'])

    def excess(self):
        fig,axs=plt.subplots(1,2,figsize=(10.6,4.3),layout='constrained')
        for j,(metric,xlab,threshold) in enumerate([('excess_mean_absolute_score_change','Excess absolute change (percentage points)',None),('excess_alert_switch_rate','Excess alert switching (percentage points)',.02)]):
            group_forest(axs[j],self.data['excess'],MEM,'condition',CONDS[1:],COND_COLOR[1:],metric,threshold=threshold,scale=100,xlabel=xlab,ref=0,marker_labels=COND_LABEL[1:] if j==0 else None)
            axs[j].set_title(['A  Probability change','B  Alert switching (2% threshold)'][j],loc='left')
            if j:axs[j].tick_params(labelleft=False)
        fig.suptitle('Perturbation variability beyond identical-input reruns\n'+cohort_line(self.coh['global_stability']),fontsize=12)
        self.save(fig,'figure_05_excess_variability','Excess variability','Perturbation metric minus the identical-input reference metric on the same global cohort. Intervals are paired patient-cluster bootstrap intervals. This is a descriptive contrast, not a causal adjustment.',['excess','cohorts'])

    def temporal(self):
        fig,axs=plt.subplots(1,2,figsize=(11.2,4.6),layout='constrained')
        labels=[f'{l} (n={int(one(self.data["strata"],cohort="matched",stratum=s).n_pairs):,})' for s,l in zip(STRATA,STRATA_LABEL)]
        for j,(metric,xlab,t) in enumerate([('mean_absolute_probability_change','Mean absolute change (percentage points)',None),('alert_switch_rate','Alert switch rate (%)',.02)]):
            group_forest(axs[j],self.data['temporal'],MEM,'stratum',STRATA,STRATA_COLOR,metric,threshold=t,scale=100,xlabel=xlab,marker_labels=labels if j==0 else None)
            axs[j].set_title(['A  Probability change','B  Alert switching (2% threshold)'][j],loc='left');axs[j].set_xlim(left=0)
            if j:axs[j].tick_params(labelleft=False)
        fig.suptitle('Temporal stability across consecutive hospital days',fontsize=12)
        self.save(fig,'figure_06_temporal_stability','Temporal alert stability','Original predictions at adjacent eligible cutoffs; both endpoints successfully scored by all five architectures. Stable labs require matched measured panels (at least two features) and all relative changes within the stated tolerance. 10% is primary, 20% a sensitivity analysis. Stable measured labs do not establish clinical stability. Error bars are patient-cluster intervals; zero-width intervals do not prove zero population risk.',['temporal','strata'])

    def subgroup(self):
        groups=['age_65_plus','diabetes','ckd','copd','ever_icu']; names=['Age 65+','Diabetes','CKD','COPD','Ever ICU']
        df=self.data['subgroup'];fig,axs=plt.subplots(2,3,figsize=(11.4,7.2),layout='constrained',sharex=True)
        for j,(g,label) in enumerate(zip(groups,names)):
            ax=axs.flat[j]; counts=[]
            for level in (0,1):
                for i,m in enumerate(MEM):
                    r=one(df,cohort='original',subgroup=g,level=level,model=m,input_variant='original',repeat_index=1,metric='auroc');ci(ax,r,i+(-.15 if level==0 else .15),['#777777','#0072B2'][level],marker=['o','s'][level])
                    if i==0:counts.append(int(r.positives))
            axis_forest(ax,[LABEL[m] for m in MEM] if j in (0,3) else ['']*len(MEM),'AUROC',.5)
            ax.set_title(f'{label}\nEvents: {counts[0]} / {counts[1]}',loc='left');ax.set_xlim(0,1)
        ax=axs.flat[5];ax.axis('off');ax.legend(handles=[Line2D([0],[0],color='#777777',marker='o',label='Absent / age <65'),Line2D([0],[0],color='#0072B2',marker='s',label='Present / age 65+')],loc='center',frameon=False)
        fig.suptitle('Exploratory subgroup discrimination — original cohort',fontsize=13)
        self.save(fig,'figure_07_subgroup_auroc','Epidemiological subgroup performance','Original matched cohort, stratified by age, diabetes, chronic kidney disease (CKD), chronic obstructive pulmonary disease (COPD), and ever-ICU status. Event counts are shown as absent/present. 95% patient-cluster intervals are pointwise; suppressed intervals are not drawn. Small event counts, overlapping subgroups and no interaction tests limit interpretation.',['subgroup','cohorts'])

    def tradeoff(self):
        fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained'); d=self.data['original']
        for i,m in enumerate(MEM):
            r=one(d,memory_model=m,input_variant='original',repeat_index=1);p=select_model(self.data['performance'],m,'auroc','original');x=r.avg_total_llm_tokens
            ax.vlines(x,p.ci_lower,p.ci_upper,color=COLOR[m],lw=1.6);ax.scatter(x,p.estimate,color=COLOR[m],s=55,zorder=3)
            offsets={'full_history':(7,-9),'sliding_window':(-7,10),'mem0':(8,-10),'letta':(-7,10),'optmem':(-8,-10)}
            dx,dy=offsets[m];ax.annotate(LABEL[m],(x,p.estimate),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',fontsize=9)
        ax.axhline(.5,color='#777777',ls='--',lw=1);ax.set(xlabel='Mean total LLM tokens per patient-day',ylabel='AUROC',title='Predictive discrimination versus token consumption\n'+cohort_line(self.coh['original']));ax.grid(alpha=.2);ax.margins(x=.18,y=.15)
        self.save(fig,'figure_08_performance_efficiency','Performance–efficiency trade-off','Original matched cohort for both AUROC and total LLM tokens. Vertical intervals represent AUROC uncertainty only; token counts exclude embedding and database overhead. Lower token consumption and higher discrimination are desirable.',['original','performance','cohorts'])

    def paired(self):
        df=self.data['paired'];fig,axs=plt.subplots(1,2,figsize=(10.4,4.2),layout='constrained');models=[m for m in ALL if m!='sliding_window']
        for j,(ax,metric) in enumerate(zip(axs,METRICS)):
            for i,m in enumerate(models):
                q=df[(df.cohort=='original')&(df.metric==metric)]; direct=q[(q.model_a=='sliding_window')&(q.model_b==m)]
                if len(direct)==1:r=direct.iloc[0].copy()
                else:
                    r=one(q,model_a=m,model_b='sliding_window').copy();r['estimate'],r['ci_lower'],r['ci_upper']=-r.estimate,-r.ci_upper,-r.ci_lower
                ci(ax,r,i,COLOR[m])
            axis_forest(ax,[LABEL[m] for m in models],f'{MLABEL[j]} difference',0)
            ax.set_title(['A  AUROC','B  AUPRC'][j],loc='left')
            if j:ax.tick_params(labelleft=False)
        fig.suptitle('Paired predictive performance relative to Sliding Window\n'+cohort_line(self.coh['original']),fontsize=12)
        self.save(fig,'figure_s02_paired_performance','Paired performance differences','Comparison model minus Sliding Window. Positive values favor the comparison model; intervals crossing zero do not establish a difference. Pointwise paired bootstrap intervals are unadjusted for multiple comparisons.',['paired','cohorts'])

    def variants(self):
        d=self.data['global'];fig,axs=plt.subplots(1,2,figsize=(10.6,4.3),layout='constrained');variants=[('original',1),('reformatted',1),('repeated',1),('original',2)]; labels=['Original','Reformatted','Repeated observations','Identical rerun']; colors=['#555555','#0072B2','#D55E00','#009E73']
        for j,(ax,metric) in enumerate(zip(axs,METRICS)):
            for i,m in enumerate(MEM):
                for k,(v,rep) in enumerate(variants):
                    r=one(self.data['performance'],cohort='global_stability',model=m,input_variant=v,repeat_index=rep,metric=metric);ci(ax,r,i+np.linspace(-.3,.3,4)[k],colors[k],marker=['o','s','^','D'][k])
            axis_forest(ax,[LABEL[m] for m in MEM],MLABEL[j],.5 if j==0 else self.coh['global_stability'].prevalence)
            if j:ax.tick_params(labelleft=False);ax.set_xlim(left=0)
        axs[0].legend(handles=[Line2D([0],[0],marker=['o','s','^','D'][i],color=c,label=l,ms=5) for i,(l,c) in enumerate(zip(labels,colors))],frameon=False,loc='upper center',bbox_to_anchor=(1.05,-.16),ncol=4)
        fig.suptitle('Discrimination across input conditions\n'+cohort_line(self.coh['global_stability']),fontsize=12)
        self.save(fig,'figure_s03_variant_performance','Performance under perturbations','All four conditions evaluated on the global matched cohort. Intervals are pointwise 95% patient-cluster intervals. Selecting the best perturbation after observing these results would be post hoc.',['global','performance','cohorts'])

    def coverage(self):
        d=self.data['coverage'];fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained');variants=[('original',1),('reformatted',1),('repeated',1),('original',2)]; labels=['Original','Reformatted','Repeated observations','Identical rerun']; colors=['#555555','#0072B2','#D55E00','#009E73']
        y=np.arange(len(MEM)); width=.17
        for j,(v,rep) in enumerate(variants):
            vals=[]
            for m in MEM:
                r=one(d,memory_model=m,input_variant=v,repeat_index=rep);vals.append(100*r.failed/r.attempted)
            yy=y+(j-1.5)*width;ax.barh(yy,vals,height=width*.85,color=colors[j],label=labels[j]);
            for yi,val in zip(yy,vals):
                if val>0:ax.text(val+.07,yi,f'{val:.2f}%',va='center',fontsize=8)
        axis_forest(ax,[LABEL[m] for m in MEM],'Failed attempts (%)');ax.set_xlim(0,max(5,100*d.failed.max()/d.attempted.min()*1.3));ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2)
        ax.set_title('Prediction coverage across input conditions')
        self.save(fig,'figure_s04_prediction_failures','Prediction coverage','Failed attempts divided by all attempted predictions for each condition, before excluding short follow-up. Zero failures are represented by zero-length bars. Failure reasons require the separate failure breakdown table.',['coverage'])

    def run(self):
        self.pipeline();self.performance();self.efficiency();self.perturbation();self.excess();self.temporal();self.subgroup();self.tradeoff();self.performance(clinical=True);self.paired();self.variants();self.coverage()
        manifest={'sources':self.sources,'settings':{'llm_label':self.args.llm_label,'dpi':self.args.dpi,'formats':self.args.formats,'alert_threshold':.02,'confidence_level':.95},'figures':self.figures}
        (self.out/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        lines=['# Figure captions','', 'All plots use aggregate tables only. Probability changes are expressed in percentage points; alert rates in percent. No new bootstrap or inference is performed.','']
        for f in self.figures:lines.extend([f"## {f['figure']} — {f['title']}",f['caption'],''])
        (self.out/'figure_captions.md').write_text('\n'.join(lines),encoding='utf-8')
        print(f'Finished: {len(self.figures)} figures in {self.out.resolve()}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--llm-model',default='google/gemma-4-31B-it')
    p.add_argument('--llm-label',help='Display label; defaults to requested model ID')
    p.add_argument('--root',type=Path,default=Path('.'),help='Project root')
    p.add_argument('--out',type=Path,help='Output directory (default ROOT/figures)')
    p.add_argument('--bootstrap-dir',type=Path,help='Override bootstrap aggregate directory')
    p.add_argument('--original-dir',type=Path,help='Override original five-model evaluation directory')
    p.add_argument('--stability-dir',type=Path,help='Override global stability evaluation directory')
    p.add_argument('--temporal-dir',type=Path,help='Override temporal aggregate directory')
    p.add_argument('--dpi',type=int,default=300)
    p.add_argument('--formats',nargs='+',choices=['png','pdf','svg'],default=['png','pdf'])
    a=p.parse_args()
    a.llm_label=a.llm_label or ('Gemma 4 31B' if a.llm_model=='google/gemma-4-31B-it' else a.llm_model)
    if a.dpi<72: p.error('--dpi must be at least 72')
    a.formats=list(dict.fromkeys(a.formats))
    for k,default in [('bootstrap','evaluation_bootstrap_gemma31b'),('original','evaluation_all_memory_gemma31b'),('stability','evaluation_stability_gemma31b'),('temporal','evaluation_temporal_stability_gemma31b')]:
        if getattr(a,k+'_dir') is None:setattr(a,k+'_dir',a.root/default)
    if a.out is None:a.out=a.root/'figures_gemma31b'
    configure();Generator(a).run()

if __name__=='__main__': main()