#!/usr/bin/env python3
"""Publication figures from aggregate HOI results. Optional local ROC/PR rebuild.
No training, inference or network calls. Keep patient-level scores on approved systems.
"""
import argparse, json, hashlib, os, shutil, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

MEM=['full_history','sliding_window','mem0','letta','optmem']
ML=['Full history','Sliding window','Mem0','Letta','OptMem']
LL=['llama','gemma']; LLN=['Llama 3.2 3B','Gemma 4 31B']; LC=['#286486','#b65f38']
NAMES=dict(zip(MEM,ML)); NAMES.update(dict(logistic_regression='Logistic regression',random_forest='Random forest',catboost='CatBoost',tabpfn_35='TabPFN 3.5',tabicl_v2='TabICLv2',gru='GRU',length_of_stay='Elapsed length of stay',decision_tree='Decision tree',naive_bayes='Naive Bayes',xgboost='XGBoost',feedforward_nn='Feedforward NN',autoencoder_knn='Autoencoder + KNN',gemma4_e2b='Gemma 4 E2B',gemma4_e4b='Gemma 4 E4B',gemma4_31b='Gemma 4 31B',llama32_3b='Llama 3.2 3B',partial_sofa_lab='Partial SOFA'))
CAT={**{x:'Statistical / ML' for x in ['logistic_regression','random_forest','catboost','decision_tree','naive_bayes','xgboost']},**{x:'Tabular foundation' for x in ['tabpfn_35','tabicl_v2']},**{x:'Neural' for x in ['gru','feedforward_nn','autoencoder_knn']},**{x:'LLM' for x in ['gemma4_e2b','gemma4_e4b','gemma4_31b','llama32_3b']},'length_of_stay':'Clinical heuristic','partial_sofa_lab':'Clinical heuristic'}
CC={'Statistical / ML':'#286486','Tabular foundation':'#8064a2','Neural':'#39836e','LLM':'#b65f38','Clinical heuristic':'#7d7d7d'}
MET=['auroc','auprc_average_precision']; MN=['AUROC','Average precision (AUPRC)']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','legend.fontsize':8,'svg.fonttype':'none','figure.dpi':120,'savefig.dpi':300,'axes.axisbelow':True})

def read(d,n): return pd.read_csv(d/(n+'.csv'))
def save(fig,out,name):
    for ext in ['png','svg']: fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)
def panel(ax,s): ax.set_title(s,loc='left',pad=10)
def legend(ax): ax.legend(handles=[Line2D([0],[0],marker='o',linestyle='None',color=c,label=n) for c,n in zip(LC,LLN)],frameon=False,loc='best')
def forest(ax,d,metric=None,ref=None):
    for i,(l,c) in enumerate(zip(LL,LC)):
        z=d[d.llm.eq(l)].set_index('memory_model').reindex(MEM); y=np.arange(5)+(i-.5)*.25
        ax.hlines(y,z.ci_lower,z.ci_upper,color=c,lw=1.6); ax.scatter(z.estimate,y,color=c,s=25,zorder=3)
    ax.set_yticks(np.arange(5),ML); ax.invert_yaxis(); ax.grid(axis='x',alpha=.18)
    if ref is not None: ax.axvline(ref,color='#777777',ls='--',lw=1)
    if metric: ax.set_xlabel(metric)
def one(d,**kwargs):
    for k,v in kwargs.items(): d=d[d[k].eq(v)]
    if len(d)!=1: raise ValueError(f'Expected one row: {kwargs}; found {len(d)}')
    return d.iloc[0]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--unified',type=Path,required=True); p.add_argument('--cross',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--project-root',type=Path,help='Optional: local project with saved scores and unified evaluator; rebuild ROC/PR panels'); p.add_argument('--audit',type=Path,help='Optional context-equivalence audit CSV'); a=p.parse_args()
    os.umask(0o077)
    if a.out.exists(): p.error('Choose a fresh output folder')
    u=a.unified; x=a.cross; out=a.out
    uc=json.loads((u/'comparison_config.json').read_text()); xc=json.loads((x/'comparison_config.json').read_text())
    co=read(x,'cohorts'); bp=read(u,'model_comparison'); bc=read(u,'performance_ci'); pc=read(x,'performance_ci'); ef=read(x,'efficiency_comparison'); st=read(x,'stability_ci'); te=read(x,'temporal_ci'); sg=read(x,'subgroup_metrics'); sc=read(u,'screening_budget'); dif=read(x,'paired_performance_differences'); cv=read(x,'prediction_coverage')
    e=one(co,cohort='eligible'); o=one(co,cohort='original_common'); g=one(co,cohort='stability_common'); pp=bp[bp.cohort.eq('primary')]; p0=pc[pc.cohort.eq('original_common') & pc.condition.eq('original')]; ts=te[(te.stratum=='all_pairs')&(te.metric=='mae')]
    if len(pp)!=16 or len(p0)!=20 or len(ef)!=10 or len(ts)!=10: raise ValueError('Unexpected model/condition counts')
    for d in (pp,p0,ef):
        for col in ('n_days','n_patients','n_admissions','positives'):
            if not d[col].eq(o[col]).all(): raise ValueError(f'Original common cohort mismatch: {col}')
    if not st.n_days.eq(g.n_days).all() or uc['n_bootstrap']!=xc['n_bootstrap']: raise ValueError('Stability cohort or bootstrap mismatch')
    for col in ('auroc','auprc_average_precision'):
        for l in LL:
            for m in MEM:
                z=one(p0,llm=l,memory_model=m,metric=col); r=one(ef,llm=l,memory_model=m)
                if not np.isclose(z.estimate,r[col],atol=1e-10): raise ValueError('Efficiency performance mismatch')
    for l,model in [('llama','llama32_3b'),('gemma','gemma4_31b')]:
        r=one(pp,model=model)
        for met in MET:
            if not np.isclose(r[met],one(p0,llm=l,memory_model='full_history',metric=met).estimate,atol=1e-10): raise ValueError('Baseline and memory comparison differ')
    mismatches=[k+'.jsonl' for k,v in xc['context_hash_matches'].items() if not v]; audit_status='Not independently checked by this generator'
    if a.audit:
        au=pd.read_csv(a.audit)
        if set(au.context_file)!=set(mismatches) or not au.status.eq('exact_context_match').all() or not au.different_contexts.eq(0).all() or not au.llama_only.eq(0).all() or not au.gemma_only.eq(0).all() or not au.identical_contexts.eq(au.shared_rows).all() or not au.shared_rows.eq(au.llama_rows).all() or not au.shared_rows.eq(au.gemma_rows).all(): raise ValueError('Context audit mismatch')
        audit_status=f'{len(mismatches)} differing files verified, {int(au.identical_contexts.sum()):,} matching context rows'
    out.mkdir(parents=True); figs=out/'figures'; figs.mkdir(); tables=out/'tables'; tables.mkdir()
    captions=[]
    def finish(fig,name,caption): save(fig,figs,name); captions.append((name,caption))
    # 1: conceptual methodology, no fabricated causal links
    fig,ax=plt.subplots(figsize=(9,4.6)); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
    def block(cx,cy,w,h,label,fc='#f1f5f7'):
        ax.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,boxstyle='round,pad=0.012,rounding_size=0.014',facecolor=fc,edgecolor='#70838d',lw=.9)); ax.text(cx,cy,label,ha='center',va='center',fontsize=9)
    def arrow(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',color='#687983',lw=1.1))
    block(.5,.88,.48,.12,'MIMIC-IV longitudinal observations\nFirst culture-confirmed hospital-onset infection'); arrow(.5,.81,.5,.73)
    block(.5,.65,.48,.12,'Daily prediction cutoff\nNext 24 h outcome; eligible at-risk patient-days'); arrow(.37,.58,.22,.48); arrow(.63,.58,.78,.48)
    block(.24,.37,.41,.19,'Five memory representations\nFull history · Sliding window · Mem0\nLetta · OptMem\nLlama 3.2 3B and Gemma 4 31B','#eaf2f6'); block(.76,.37,.41,.19,'Predictive comparison\nSupervised and foundation models\nFour full-history LLMs\nElapsed stay and partial SOFA','#f7eee8'); arrow(.24,.26,.38,.19); arrow(.76,.26,.62,.19)
    block(.5,.11,.72,.13,'Matched evaluation • patient-cluster bootstrap\nDiscrimination, efficiency, stability and screening budget'); finish(fig,'fig01_framework','Research workflow. Supervised models use patient-disjoint folds; LLM memory analyses use saved predictions. Not a transmission simulator.')
    # 2: distinguish parallel cohorts, not sequential attrition of clinical cohort
    fig,ax=plt.subplots(figsize=(8,3)); clinical=bp[bp.cohort.eq('clinical_complete_case')].iloc[0]; labels=['Eligible','Original common','Stability common','Clinical complete case']; counts=[e.n_days,o.n_days,g.n_days,clinical.n_days]; pos=[e.positives,o.positives,g.positives,clinical.positives]
    y=np.arange(4); ax.barh(y,counts,color=['#8595a1','#286486','#39836e','#b65f38'],height=.55); ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlabel('Patient-days'); ax.set_xlim(0,max(counts)*1.35)
    for i,(n,k) in enumerate(zip(counts,pos)): ax.text(n+80,i,f'{int(n):,} | {int(k)} positive',va='center',fontsize=9)
    finish(fig,'fig02_cohorts','Eligible and analysis cohorts; clinical complete case is a separate subset of the original common cohort, not a subset of stability by design.')
    # 3: shared model ordering based on AUROC
    order=pp.sort_values('auroc',ascending=False).model.tolist(); fig,axs=plt.subplots(1,2,figsize=(10,6.5),sharey=True,layout='constrained')
    for ax,met,title,ref in zip(axs,MET,MN,[.5,o.prevalence]):
        d=bc[(bc.cohort=='primary')&(bc.metric==met)].set_index('model').reindex(order); yy=np.arange(len(order))
        for i,m in enumerate(order):
            z=d.loc[m]; color=CC[CAT[m]]; ax.hlines(i,z.ci_lower,z.ci_upper,color=color,lw=1.4); ax.scatter(z.estimate,i,color=color,s=23,zorder=3)
        ax.axvline(ref,color='#777777',ls='--',lw=1); ax.set_xlabel(title); ax.grid(axis='x',alpha=.15)
    axs[0].set_yticks(np.arange(len(order)),[NAMES[m] for m in order]); axs[0].invert_yaxis(); panel(axs[0],'A  Discrimination'); panel(axs[1],'B  Average precision'); axs[1].legend(handles=[Line2D([0],[0],marker='o',ls='None',color=c,label=k) for k,c in CC.items()],frameon=False,loc='upper right',fontsize=7)
    finish(fig,'fig03_predictive_baselines',f'16 predictors on {int(o.n_days):,} matched patient-days. Patient-cluster 95% intervals; dashed references are 0.5 AUROC and observed prevalence for AP. Partial SOFA is reported separately.')
    # 4: optional exact score-based curves, otherwise copy prior curves without claiming redesign
    if a.project_root:
        root=a.project_root.resolve(); sys.path.insert(0,str(root)); import evaluate_unified_baselines as eu
        args=SimpleNamespace(root=root,paper_dir=root/'evaluation_predictive_baselines',input_dir=root/'cleaned_labeled_sql',targets=root/'patient_histories/prediction_targets.csv',llama_dir=root/'predictions_baseline_3b',gemma_dir=root/'predictions_baseline_gemma31b',e2b_dir=root/'predictions_gemma4_e2b',e4b_dir=root/'predictions_gemma4_e4b',clinical=root/'evaluation_clinical_score_gemma31b/clinical_score_predictions.csv')
        d,_=eu.load(args); d=d.dropna(subset=order); y=d[eu.Y]; from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
        if len(d)!=o.n_days or y.sum()!=o.positives: raise ValueError('Curve cohort differs')
        for m in order:
            r=one(pp,model=m)
            if not np.allclose([roc_auc_score(y,d[m]),average_precision_score(y,d[m])],[r.auroc,r.auprc_average_precision],atol=1e-10): raise ValueError('Curve scores differ from verified aggregate metrics')
        groups=[[m for m in order if CAT[m]!='LLM'],[m for m in order if CAT[m]=='LLM']]; fig,axs=plt.subplots(2,2,figsize=(10,8),layout='constrained')
        for i,group in enumerate(groups):
            for j,m in enumerate(group):
                c=plt.get_cmap('tab20')(j); f,t,_=roc_curve(y,d[m]); pr,re,_=precision_recall_curve(y,d[m]); axs[0,i].plot(f,t,color=c,label=NAMES[m],lw=1.2); axs[1,i].step(re,pr,where='post',color=c,lw=1.2)
            axs[0,i].plot([0,1],[0,1],ls='--',color='gray'); axs[0,i].set(xlabel='False positive rate',ylabel='True positive rate'); axs[0,i].legend(frameon=False,fontsize=6.5,loc='lower right'); axs[1,i].axhline(o.prevalence,ls='--',color='gray'); axs[1,i].set(xlabel='Recall',ylabel='Precision',ylim=(0,.08)); panel(axs[0,i],['A  Non-LLM ROC','B  LLM ROC'][i]); panel(axs[1,i],['C  Non-LLM PR (zoom)','D  LLM PR (zoom)'][i])
        finish(fig,'fig04_roc_pr','ROC and precision-recall curves recomputed locally from matched saved scores; PR panels zoom to precision 0–0.08, so high-precision points are clipped. See full original PR curve for the complete range.')
    else:
        for name in ('roc_curves','pr_curves'):
            f=next((u/(name+'.'+ext) for ext in ('png','webp') if (u/(name+'.'+ext)).exists()),None)
            if f: shutil.copy2(f,figs/('fig04_original_'+f.name))
        captions.append(('fig04_original_roc/pr','Existing ROC and precision-recall figures, retained unchanged. Redesigned panels require --project-root on ICE; no curve reconstructed from image pixels.'))
    # 5
    fig,axs=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,met,title,ref in zip(axs,MET,MN,[.5,o.prevalence]): forest(ax,p0[p0.metric.eq(met)],title,ref); panel(ax,'A  AUROC' if met=='auroc' else 'B  Average precision')
    fig.legend(handles=[Line2D([0],[0],marker='o',ls='None',color=c,label=n) for c,n in zip(LC,LLN)],loc='upper center',bbox_to_anchor=(.5,1.04),ncol=2,frameon=False); fig.get_layout_engine().set(rect=(0,0,1,.92)); finish(fig,'fig05_memory_performance',f'Original-input memory comparison on {int(o.n_days):,} common days. 95% patient-cluster bootstrap intervals; references are random discrimination and prevalence.')
    # 6
    fig,axs=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,col,title in zip(axs,['avg_prediction_input_tokens_reduction_pct','avg_total_llm_tokens_reduction_pct'],['A  Prediction input tokens','B  Total accounted LLM tokens']):
        for i,l in enumerate(LL): q=ef[ef.llm.eq(l)].set_index('memory_model').reindex(MEM); ax.bar(np.arange(5)+(i-.5)*.36,q[col],width=.36,color=LC[i],label=LLN[i])
        ax.axhline(0,color='gray',lw=.8); ax.set_xticks(np.arange(5),ML,rotation=24,ha='right'); ax.set_ylabel('Reduction vs own full history (%)'); panel(ax,title)
    axs[0].legend(frameon=False); finish(fig,'fig06_token_efficiency','Within-LLM reductions relative to its full history, on original common days. Negative values denote increased total accounted tokens; memory construction costs included where recorded. Tokenizers differ.')
    # 7: plot relative total cost against AUROC change; labels numbered to avoid collision
    fig,axs=plt.subplots(1,2,figsize=(9,3.6),layout='constrained',sharey=True)
    for i,(ax,l) in enumerate(zip(axs,LL)):
        q=ef[ef.llm.eq(l)].set_index('memory_model').reindex(MEM); xx=q.avg_total_llm_tokens_reduction_pct; yy=q.auroc-q.auroc.iloc[0]
        for j,m in enumerate(MEM): ax.scatter(xx.iloc[j],yy.iloc[j],color=LC[i],s=80); ax.annotate(str(j+1),(xx.iloc[j],yy.iloc[j]),ha='center',va='center',color='white',fontsize=7,fontweight='bold')
        ax.axhline(0,ls='--',color='gray',lw=.8); ax.axvline(0,ls='--',color='gray',lw=.8); ax.set_xlabel('Total token reduction (%)'); panel(ax,LLN[i]); ax.grid(alpha=.15)
    axs[0].set_ylabel('AUROC change vs full history'); fig.supxlabel('1 Full history   2 Sliding window   3 Mem0   4 Letta   5 OptMem',fontsize=8); finish(fig,'fig07_tradeoff','Point estimates of the performance–total token trade-off. Positive x denotes token savings; positive y denotes improved AUROC. Not a formal Pareto significance test.')
    # 8
    fig,axs=plt.subplots(2,2,figsize=(9,6.5),layout='constrained')
    for ax,c,title in zip(axs.flat[:3],['identical','reformatted','repeated'],['A  Identical rerun','B  Reformatted','C  Repeated observation']): forest(ax,st[(st.condition==c)&(st.metric=='mae')],'Mean absolute probability change'); panel(ax,title)
    legend(axs[0,0]); ax=axs[1,1]; q=st[st.metric.eq('excess_mae')];
    for i,l in enumerate(LL):
        for j,c in enumerate(['reformatted','repeated']):
            z=q[(q.llm==l)&(q.condition==c)].set_index('memory_model').reindex(MEM); y=np.arange(5)+(i*2+j-1.5)*.18; ax.hlines(y,z.ci_lower,z.ci_upper,color=LC[i],lw=1.3); ax.scatter(z.estimate,y,color=LC[i],marker=['o','s'][j],s=17)
    ax.set_yticks(np.arange(5),ML); ax.invert_yaxis(); ax.axvline(0,color='gray',ls='--'); ax.set_xlabel('MAE minus identical-rerun MAE'); panel(ax,'D  Excess variability'); ax.legend(handles=[Line2D([0],[0],marker=m,ls='None',color='#666666',label=n) for m,n in [('o','Reformatted'),('s','Repeated')]],frameon=False,fontsize=7)
    finish(fig,'fig08_perturbation_stability',f'All 40 configurations matched on {int(g.n_days):,} days. Panel D subtracts ordinary identical-input variability; unadjusted 95% paired bootstrap intervals.')
    # 9
    fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained'); forest(axs[0],ts,'Consecutive-day absolute change'); panel(axs[0],'A  All adjacent pairs'); fig.legend(handles=[Line2D([0],[0],marker='o',ls='None',color=c,label=n) for c,n in zip(LC,LLN)],loc='upper center',bbox_to_anchor=(.5,1.04),ncol=2,frameon=False); fig.get_layout_engine().set(rect=(0,0,1,.92)); q=te[(te.metric=='mae')&(te.stratum=='stable_10pct')]; forest(axs[1],q,'Consecutive-day absolute change'); panel(axs[1],'B  Relatively stable lab panels'); finish(fig,'fig09_temporal_stability',f'All {int(ts.n_pairs.iloc[0]):,} adjacent pairs and stable measured laboratory subset (n={int(q.n_pairs.iloc[0])}). Changes are not necessarily errors; stable labs do not prove clinical stability.')
    # 10: suppressed groups retain blank cells, not counts
    labels={('age_65_plus',0):'Age <65',('age_65_plus',1):'Age ≥65',('diabetes',0):'No diabetes',('diabetes',1):'Diabetes',('ckd',0):'No CKD',('ckd',1):'CKD',('copd',0):'No COPD',('copd',1):'COPD',('ever_icu',0):'No ICU during admission',('ever_icu',1):'ICU during admission'}
    fig,axs=plt.subplots(1,2,figsize=(9,4.8),layout='constrained'); from matplotlib.colors import TwoSlopeNorm
    for i,(ax,l) in enumerate(zip(axs,LL)):
        arr=np.array([[one(sg,llm=l,memory_model=m,subgroup=k,level=v).auroc for m in MEM] for k,v in labels]); im=ax.imshow(arr,cmap='RdBu',norm=TwoSlopeNorm(vmin=.30,vcenter=.5,vmax=.80),aspect='auto'); ax.set_xticks(np.arange(5),ML,rotation=35,ha='right'); ax.set_yticks(np.arange(len(labels)),list(labels.values()) if i==0 else ['']*len(labels)); panel(ax,LLN[i]);
        for r in range(arr.shape[0]):
            for c in range(arr.shape[1]): ax.text(c,r,'—' if not np.isfinite(arr[r,c]) else f'{arr[r,c]:.2f}',ha='center',va='center',fontsize=8,color='white' if np.isfinite(arr[r,c]) and abs(arr[r,c]-.5)>.16 else '#222222')
    fig.colorbar(im,ax=axs,shrink=.75,label='AUROC'); finish(fig,'fig10_subgroup_performance','Descriptive subgroup AUROC, original common cohort. Dash indicates suppressed estimate; no subgroup superiority or disparity inference. ICU is admission-level ever-ICU status.')
    # 11 show all as heatmap of recall; top model lines omitted to avoid post hoc emphasis
    q=sc[sc.cohort.eq('primary')].pivot(index='model',columns='budget_fraction',values='expected_recall').reindex(order); fig,ax=plt.subplots(figsize=(6.5,6.1),layout='constrained'); im=ax.imshow(q.to_numpy()*100,cmap='Blues',vmin=0,vmax=max(50,q.max().max()*100),aspect='auto'); ax.set_yticks(np.arange(len(order)),[NAMES[m] for m in order]); ax.set_xticks(np.arange(len(q.columns)),[f'{v:.0%}' for v in q.columns]); ax.set_xlabel('Fraction of patient-days screened');
    for i in range(len(order)):
        for j in range(len(q.columns)):
            z=q.iloc[i,j]*100; ax.text(j,i,f'{z:.1f}',ha='center',va='center',color='white' if z>30 else '#222222',fontsize=8)
    fig.colorbar(im,ax=ax,shrink=.7,label='Expected recall (%)'); finish(fig,'fig11_screening_budget','Retrospective expected recall at fixed screening budgets, accounting for uniformly broken score ties at the cutoff. Random screening expectation is approximately the budget fraction; no prospective deployment claim.')
    # 12
    fig,axs=plt.subplots(1,2,figsize=(9,3.4),layout='constrained'); q=dif[(dif.cohort=='original_common')&(dif.contrast=='difference_of_memory_effects_gemma_minus_llama')]
    for ax,met,title in zip(axs,MET,MN):
        z=q[q.metric.eq(met)].set_index('memory_model').reindex(MEM[1:]); y=np.arange(4); ax.hlines(y,z.ci_lower,z.ci_upper,color='#536f7d',lw=1.8); ax.scatter(z.estimate,y,color='#286486',s=27); ax.axvline(0,ls='--',color='gray'); ax.set_yticks(y,ML[1:]); ax.invert_yaxis(); ax.set_xlabel('Gemma effect − Llama effect'); ax.xaxis.set_major_locator(MaxNLocator(5)); panel(ax,title); ax.grid(axis='x',alpha=.15)
    finish(fig,'fig12_memory_interaction','Difference of memory effects: (Gemma memory − Gemma full history) − (Llama memory − Llama full history). Patient-paired 95% intervals, exploratory and not multiplicity adjusted.')
    # Manuscript tables retain machine-readable data and explicit cohort labels.
    for name,d in [('table01_cohorts',co),('table02_predictive_performance',bp),('table03_predictive_intervals',bc[['cohort','model','metric','estimate','ci_lower','ci_upper','valid_bootstraps','n_days','positives']]),('table04_memory_performance',p0),('table05_memory_efficiency',ef),('table06_stability',st),('table07_temporal',te),('table08_subgroups',sg[~sg.few_positive_patients].copy()),('table09_screening',sc),('table10_memory_contrasts',dif),('table11_prediction_coverage',cv)]: d.to_csv(tables/(name+'.csv'),index=False)
    for base,folder in [('paired_performance_differences',u),('paired_stability_differences',x),('paired_temporal_differences',x)]: shutil.copy2(folder/(base+'.csv'),tables/('supplement_'+('baseline_' if folder==u else '')+base+'.csv'))
    lines=['# Publication figure captions','',f'Context audit: {audit_status}.',f'Bootstrap iterations: {xc["n_bootstrap"]}. Intervals are conditional on saved predictions; no refitting. Pairwise intervals are exploratory, unadjusted for multiplicity.','']
    for n,c in captions: lines += [f'## {n}',c,'']
    lines += ['## Export notes','No patient-level records included. Review all aggregate results and subgroup/stratum counts against institutional data-use and disclosure requirements before sharing. Figures 3–12 distinguish original, stability, temporal and clinical cohorts. Different model families/backends/tokenizers prevent size-only causal claims. The baseline comparison contrasts supervised fitting with prompted LLM inference; it is not a replication of NeurABM.']
    (out/'figure_captions.md').write_text('\n'.join(lines)); manifest={'unified_files':{p.name:sha(p) for p in u.iterdir() if p.suffix in ['.csv','.json']},'cross_files':{p.name:sha(p) for p in x.iterdir() if p.suffix in ['.csv','.json']},'context_audit':audit_status,'curves_rebuilt':bool(a.project_root),'bootstrap':xc['n_bootstrap']}; (out/'provenance.json').write_text(json.dumps(manifest,indent=2)); print(f'Done: {out}')

if __name__=='__main__': main()
