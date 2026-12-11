from pathlib import Path
import pandas as pd, numpy as np, zipfile, hashlib, json, shutil
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
O=Path(__file__).resolve().parents[1]; T=O/'tables'; F=O/'figures'; L=O/'latex'
models=['Llama 3B','Gemma 31B']; mode_order=['today','window3','prior_score','assessment','assessment_window3']; policy_order=['daily_today','daily_assessment','periodic2','cart']
mode_names=dict(zip(mode_order,['Today only','Three-day window','Prior score','Assessment','Assessment + window'])); policy_names=dict(zip(policy_order,['Daily today','Daily assessment','Every two days + memory','CART + memory']))
primary=pd.read_csv(T/'patient_memory_primary.csv'); controlled=pd.read_csv(T/'patient_memory_controlled.csv'); consistency=pd.read_csv(T/'equivalent_input_consistency.csv'); prop=pd.read_csv(T/'risk_score_propagation.csv'); gate=pd.read_csv(T/'dynamic_reassessment.csv'); cart=pd.read_csv(T/'cart_and_replay.csv'); c=pd.read_csv(T/'controlled_effects.csv'); base=pd.read_csv(O/'original_results/tables/table02_predictive_performance.csv'); base=base[base.cohort.eq('primary')]
# Figures (vector PDF, SVG and raster PNG). Palette is fixed by model; axes labelled in original units.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':11,'legend.frameon':False,'figure.dpi':140,'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight','savefig.pad_inches':.15})
colors=['#355C8A','#148478'];
def save(fig,name):
    for ext in ['pdf','svg','png']: fig.savefig(F/f'{name}.{ext}',dpi=300 if ext=='png' else None)
    plt.close(fig)
def grid(ax): ax.grid(axis='x',alpha=.18); ax.set_axisbelow(True)
def legend(fig,axes):
    h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,1.105),ncol=2)
def grouped(ax,d,key,order,names,col,label,ref=None,fmt=None):
    y=np.arange(len(order)); w=.34
    for i,m in enumerate(models):
        q=d[d.llm.eq(m)].set_index(key).loc[order]; ax.barh(y+(i-.5)*w,q[col],height=w,label=m,color=colors[i]);
    ax.set_yticks(y,[names[o] for o in order]); ax.invert_yaxis(); ax.set_xlabel(label); grid(ax)
    if ref is not None: ax.axvline(ref,ls='--',color='#707070',lw=1)
    if fmt: ax.xaxis.set_major_formatter(fmt)
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained'); grouped(axs[0],primary,'model',mode_order,mode_names,'auroc','AUROC',.5); grouped(axs[1],primary,'model',mode_order,mode_names,'ap','Average precision',51/6254); axs[0].set_xlim(0,.7); axs[1].set_xlim(0,.013); legend(fig,axs); save(fig,'ext01_patient_memory_performance')
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained'); grouped(axs[0],primary,'model',mode_order,mode_names,'mean_tokens','Mean input + output tokens'); grouped(axs[1],primary,'model',mode_order,mode_names,'temporal_mae','Adjacent-day probability MAE'); legend(fig,axs); save(fig,'ext02_cost_and_temporal_variability')
fig,axs=plt.subplots(1,2,figsize=(9,2.7),layout='constrained');
for ax,met in zip(axs,['auroc','ap']):
    for i,m in enumerate(models):
        r=c[c.llm.eq(m)].iloc[0]; v=r['delta_'+met]; low=r['delta_'+met+'_low']; hi=r['delta_'+met+'_high']; ax.errorbar(v,i,xerr=[[v-low],[hi-v]],fmt='o',capsize=4,color=colors[i]);
    ax.set_yticks([0,1],models); ax.invert_yaxis(); ax.axvline(0,color='#777777',ls='--'); ax.set_xlabel('Change in '+('AUROC' if met=='auroc' else 'average precision')); grid(ax)
save(fig,'ext03_controlled_memory_effect')
fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained');
for ax,m in zip(axs,models):
    q=consistency[(consistency.llm==m)&(consistency['mode']=='memory_minus_window')].set_index('variant').loc[['reformatted','duplicated']]; y=np.arange(2); v=q.excess_mae.to_numpy(); ax.errorbar(v,y,xerr=[v-q.excess_low.to_numpy(),q.excess_high.to_numpy()-v],fmt='o',capsize=4,color=colors[models.index(m)]); ax.set_yticks(y,['Reformatted','Duplicated']); ax.invert_yaxis(); ax.axvline(0,ls='--',color='#777777'); ax.set_xlabel('Memory minus window excess MAE'); ax.set_title(m); ax.set_xlim(-.009,.016); grid(ax)
save(fig,'ext04_equivalent_input_sensitivity')
fig,axs=plt.subplots(1,2,figsize=(9,3.7),sharey=True,layout='constrained');
for ax,m in zip(axs,models):
    q=prop[prop.llm.eq(m)]
    for branch,col,label in [('risk_low','#355C8A','Forced 0%'),('risk_high','#B66A2B','Forced 100%')]:
        r=q[q.branch.eq(branch)].sort_values('step'); v=r.mae.to_numpy(); ax.errorbar(r.step,v,yerr=[v-r.mae_low.to_numpy(),r.mae_high.to_numpy()-v],fmt='o-',capsize=3,color=col,label=label)
    r=q[q.branch.eq('risk_low')]; ax.plot(r.step,r.control_vs_saved_mae,'k--o',ms=3,label='Control vs. saved'); ax.set_xticks([1,2,3],['1 (100)','2 (100)','3 (85)']); ax.set_xlabel('Subsequent day (admissions)'); ax.set_title(m); ax.grid(alpha=.2)
axs[0].set_ylabel('Probability MAE'); axs[0].set_ylim(0,.075); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,1.115),ncol=3); save(fig,'ext05_risk_score_propagation')
fig,axs=plt.subplots(1,2,figsize=(10,3.5),layout='constrained'); grouped(axs[0],gate,'model',policy_order,policy_names,'auroc','AUROC',.5); grouped(axs[1],gate,'model',policy_order,policy_names,'ap','Average precision',51/6254); axs[0].set_xlim(0,.7); axs[1].set_xlim(0,.0185); legend(fig,axs); save(fig,'ext06_dynamic_reassessment_performance')
fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained'); grouped(axs[0],gate,'model',policy_order,policy_names,'all_refresh_calls','LLM refresh calls (7,202 attempted days)'); grouped(axs[1],gate,'model',policy_order,policy_names,'all_token_savings','Token savings vs. daily assessment',fmt=PercentFormatter(1)); legend(fig,axs); save(fig,'ext07_dynamic_reassessment_efficiency')
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained');
for ax,met,label in zip(axs,['auroc','ap'],['AUROC','Average precision']):
    for i,m in enumerate(models):
        q=gate[gate.llm.eq(m)].set_index('model');
        for j,p in enumerate(policy_order):
            r=q.loc[p]; ax.scatter(100*r.all_token_savings,r[met],c=colors[i],marker=['s','o','^','D'][j],s=50,label=m if j==0 else None)
            short=['Today','Daily','Periodic','CART'][j]; ax.annotate(short,(100*r.all_token_savings,r[met]),xytext=(3,(-12 if j==2 else 6)),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Token savings vs. daily assessment (%)'); ax.set_ylabel(label); ax.grid(alpha=.2); ax.axhline(.5 if met=='auroc' else 51/6254,color='#777777',ls='--',lw=1); ax.set_xlim(-3,51)
legend(fig,axs); save(fig,'ext08_reassessment_tradeoff')
fig,axs=plt.subplots(1,2,figsize=(9.2,3.4),layout='constrained');
q=cart[cart.cohort.eq('matched') & cart.model.str.startswith('CART_')].copy(); q=pd.concat([pd.DataFrame([dict(model='Original CART',auroc=float(base.loc[base.model.eq('decision_tree'),'auroc'].iloc[0]),ap=float(base.loc[base.model.eq('decision_tree'),'auprc_average_precision'].iloc[0]))]),q]); names=['Original CART','Today','Three-day window','Cumulative'];
for ax,met,label in zip(axs,['auroc','ap'],['AUROC','Average precision']):
    ax.barh(names,q[met],color=['#888888','#355C8A','#355C8A','#355C8A']); ax.invert_yaxis(); ax.set_xlabel(label); ax.axvline(.5 if met=='auroc' else 51/6008,ls='--',color='#777777'); grid(ax)
save(fig,'ext09_longitudinal_cart')
# LaTeX tables (standalone fragments, booktabs only, no exotic characters).
def tex_table(path,caption,label,heads,rows,align):
    def esc(s): return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
    lines=[r'\begin{table*}[t]',r'\centering',r'\caption{'+caption+'}',r'\label{tab:'+label+'}',r'\small',r'\begin{tabular}{'+align+'}',r'\toprule',' & '.join(map(esc,heads))+r' \\',r'\midrule']
    lines+=[' & '.join(map(esc,row))+r' \\' for row in rows]; lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']; (L/path).write_text('\n'.join(lines)+'\n')
rows=[]
for m in models:
    for mode in mode_order:
        r=primary[(primary.llm==m)&(primary.model==mode)].iloc[0]; rows.append([m,mode_names[mode],f'{r.auroc:.4f}',f'{r.ap:.5f}',f'{r.mean_tokens:.1f}',f'{r.temporal_mae:.5f}'])
tex_table('patient_memory.tex','Patient-memory inference on 6,254 eligible patient-days (51 positives). Temporal MAE is descriptive.','extension_memory',['LLM','Configuration','AUROC','AP','Tokens/day','Temporal MAE'],rows,'llrrrr')
rows=[]
for _,r in c.iterrows():
    rows.append([r.llm,f'{r.delta_auroc:+.4f} [{r.delta_auroc_low:.4f}, {r.delta_auroc_high:.4f}]',f'{r.delta_ap:+.5f} [{r.delta_ap_low:.5f}, {r.delta_ap_high:.5f}]',f'{r.token_overhead_pct:+.1f}%',f'{r.temporal_mae_change_pct:+.1f}%'])
tex_table('controlled_effects.tex','Assessment plus window minus window only; paired patient-cluster bootstrap 95\\% intervals, exploratory.','extension_controlled',['LLM','AUROC change [CI]','AP change [CI]','Token change','Temporal MAE change'],rows,'ll lrr'.replace(' ',''))
rows=[]
for m in models:
    for policy in policy_order:
        r=gate[(gate.llm==m)&(gate.model==policy)].iloc[0]; rows.append([m,policy_names[policy],f'{r.auroc:.4f}',f'{r.ap:.5f}',int(r.all_refresh_calls),f'{100*r.all_token_savings:.1f}%',f'{100*r.recall_top20_budget:.1f}%'])
tex_table('reassessment.tex','Fresh sequential reassessment. Ranking metrics use eligible days; calls and token savings use all 7,202 attempted days per LLM. Savings are relative to daily assessment.','extension_reassessment',['LLM','Policy','AUROC','AP','Calls','Token savings','Top-20% recall'],rows,'llrrrrr')
rows=[]
for _,r in consistency[consistency['mode'].eq('memory_minus_window')].iterrows(): rows.append([r.llm,r.variant,f'{r.excess_mae:+.5f}',f'[{r.excess_low:.5f}, {r.excess_high:.5f}]'])
tex_table('consistency.tex','Memory minus window excess sensitivity (perturbed MAE minus identical-rerun MAE), 100 sampled admissions. Nominal patient-cluster intervals.','extension_consistency',['LLM','Perturbation','Difference','95% CI'],rows,'llrr')
rows=[]
for _,r in prop.iterrows(): rows.append([r.llm,int(r.step),r.branch.replace('risk_',''),int(r.n),f'{r.signed_change:+.4f}',f'{r.mae:.4f}',f'[{r.mae_low:.4f}, {r.mae_high:.4f}]'])
tex_table('propagation.tex','Artificial prior-risk intervention: deviation from the unperturbed branch, not a verified clinical error.','extension_propagation',['LLM','Day','Prior','N','Signed change','MAE','95% MAE CI'],rows,'lr lrrrr'.replace(' ',''))
# Avoid double escape of head containing backslash.
p=L/'reassessment.tex'; p.write_text(p.read_text().replace(r'20\\%',r'20\%'))
print('Wrote',len(list(F.glob('*.pdf'))),'new figures and',len(list(T.glob('*.csv'))),'tables')
