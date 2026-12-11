from pathlib import Path
import json, pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
out=Path(__file__).resolve().parents[1]
T=out/'tables'; r=pd.read_csv(T/'llm_label_sensitivity.csv'); s=pd.read_csv(T/'supervised_label_sensitivity.csv'); a=pd.read_csv(T/'paired_ranking_alternative.csv'); p=pd.read_csv(T/'paired_ranking_original.csv'); st=pd.read_csv(T/'paired_stability_original.csv'); sup=pd.read_csv(T/'supervised_paired_contrasts.csv'); dyn=pd.read_csv(T/'dynamic_reassessment.csv');
assert len(r)==56 and len(s)==35 and len(a)==36 and len(p)==36
assert json.loads((out/'audits/label_sensitivity_summary.json').read_text())['independent_target_file_verified']
assert json.loads((out/'audits/supervised_completion.json').read_text())['status']=='PASS'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.labelsize':9,'axes.titlesize':11,'legend.fontsize':8,'figure.dpi':160})
colors=['#416787','#b56c36']; modes=['today','window3','prior_score','assessment','assessment_window3','periodic2','cart']; short=['Today','3-day window','Prior score','Assessment','Assessment + window','Periodic + memory','CART + memory']; models=['logistic_regression','decision_tree','random_forest','xgboost','catboost']; names=['Logistic regression','CART tree','Random Forest','XGBoost','CatBoost'];
def save(fig,name):
 for ext in ['pdf','png','svg']: fig.savefig(out/'figures'/f'{name}.{ext}',bbox_inches='tight',dpi=300 if ext=='png' else None)
 plt.close(fig)
def llm(model,panel): return r[(r.model==model)&(r.panel==panel)].set_index('mode').loc[modes]
def sv(model,source,panel): return s[(s.model==model)&(s.score_source==source)&(s.evaluation_panel==panel)].iloc[0]
fig,axs=plt.subplots(1,2,figsize=(9,4.2),sharey=True,layout='constrained')
for ax,model,label in zip(axs,['llama','gemma'],['A  Llama 3.2 3B','B  Gemma 4 31B']):
 y=np.arange(len(modes)); o=llm(model,'original_all_eligible'); alt=llm(model,'alternative_all_eligible')
 for i in y: ax.plot([o.auroc.iloc[i],alt.auroc.iloc[i]],[i,i],color='#9ca3af',lw=1.3,zorder=1)
 ax.scatter(o.auroc,y,label='Original (6,254 days)',c=colors[0],s=32,zorder=2); ax.scatter(alt.auroc,y,label='Alternative (5,953 days)',c=colors[1],marker='D',s=29,zorder=2); ax.axvline(.5,c='.4',ls='--',lw=.8); ax.set_xlim(.38,.70); ax.set_yticks(y,short); ax.invert_yaxis() if ax is axs[0] else None; ax.set_title(label,loc='left',fontweight='bold'); ax.set_xlabel('AUROC'); ax.grid(axis='x',alpha=.16)
axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=1,frameon=False); save(fig,'ext10_label_sensitivity_llm')
# Cross-model paired contrast forest; separate units panels
fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
for ax,metric,keys,labels in [(axs[0],'AUROC',['memory_same_window_llama','memory_same_window_gemma','memory_same_window_interaction_gemma_minus_llama'],['Llama effect','Gemma effect','Gemma − Llama']),(axs[1],'MAE',['temporal_memory_same_window','temporal_memory_today','temporal_prior_score','consistency_interaction_duplicated','consistency_interaction_reformatted'],['Temporal: + assessment/window','Temporal: + assessment/today','Temporal: + prior score','Duplicate excess MAE','Reformat excess MAE'])]:
 ax.axvline(0,color='.35',ls='--',lw=.8); ax.set_yticks(range(len(keys)),labels); ax.invert_yaxis(); ax.grid(axis='x',alpha=.16)
 if metric=='AUROC':
  for df,off,c,lbl in [(p,-.13,colors[0],'Original labels'),(a,.13,colors[1],'Alternative labels')]:
   z=df[df.metric=='auroc'].set_index('contrast').loc[keys]; ax.errorbar(z.estimate,np.arange(len(keys))+off,xerr=[z.estimate-z.ci_low,z.ci_high-z.estimate],fmt='o',color=c,capsize=3,label=lbl)
  ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2); ax.set_title('A  Same-window AUROC effects',loc='left',fontweight='bold')
 else:
  z=st.set_index('contrast').loc[keys]; ax.errorbar(z.estimate,range(len(keys)),xerr=[z.estimate-z.ci_low,z.ci_high-z.estimate],fmt='o',color=colors[0],capsize=3); ax.set_title('B  Stability interactions',loc='left',fontweight='bold')
 ax.set_xlabel(f'{metric} difference (95% CI)')
save(fig,'ext11_paired_interactions')
fig,axs=plt.subplots(1,2,figsize=(9,3.7),sharey=True,layout='constrained')
for ax,metric in zip(axs,['auroc','ap']):
 y=np.arange(5); vals=np.array([[sv(m,k,'alternative_all_eligible')[metric] for m in models] for k in ['saved','original_refit','alternative_refit']]);
 for i in y: ax.plot(vals[:,i],[i]*3,color='.75',lw=1)
 for j,(c,marker,label) in enumerate([(colors[0],'o','Frozen saved'),('#777777','x','Original refit'),(colors[1],'D','Alternative refit')]): ax.scatter(vals[j],y,c=c,marker=marker,label=label,zorder=3,s=33)
 ax.set_yticks(y,names); ax.grid(axis='x',alpha=.16); ax.set_xlabel('AUROC' if metric=='auroc' else 'Average precision'); ax.set_title('A  Discrimination' if metric=='auroc' else 'B  Rare-event precision',loc='left',fontweight='bold')
 if metric=='auroc': ax.axvline(.5,ls='--',color='.4',lw=.8); ax.set_xlim(.48,.75); ax.invert_yaxis()
 else: ax.axvline(67/5953,ls='--',color='.4',lw=.8); ax.set_xlim(.008,max(.033,float(vals.max())*1.08))
axs[1].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.19),ncol=3); save(fig,'ext12_supervised_refits')
# table for all models on two definitions (separate LLM and supervised sections)
llm_names={'today':'Today only','window3':'3-day window','prior_score':'Prior score','assessment':'Assessment','assessment_window3':'Assessment + window','periodic2':'Periodic + memory','cart':'CART + memory'}
def table(path,caption,label,head,rows,cols):
 txt='\\begin{table*}[t]\n\\centering\\small\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\begin{tabular}{'+cols+'}\\toprule\n'+head+r' \\ \midrule'+'\n'+'\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n\\bottomrule\\end{tabular}\n\\end{table*}\n'; path.write_text(txt)
rows=[]
for m,label in [('llama','Llama 3B'),('gemma','Gemma 31B')]:
 for i,k in enumerate(modes):
  o=llm(m,'original_all_eligible').loc[k]; z=llm(m,'alternative_all_eligible').loc[k]; rows.append([label,llm_names[k],f'{o.auroc:.4f}',f'{o.ap:.5f}',f'{z.auroc:.4f}',f'{z.ap:.5f}'])
table(out/'latex/label_llm.tex','Frozen LLM scores under the original (6,254 eligible days, 51 positives) and alternative (5,953 days, 67 positives) definitions. CART policies are not retrained.','tab:label_llm','LLM & Policy & Original AUROC & Original AP & Alternative AUROC & Alternative AP',rows,'llrrrr')
rows=[]
for m,label in zip(models,names):
 o=sv(m,'saved','original_all_eligible'); f=sv(m,'saved','alternative_all_eligible'); n=sv(m,'alternative_refit','alternative_all_eligible'); c=sup[(sup.model==m)&(sup.contrast=='refit_vs_frozen_original_refit_on_alternative')&(sup.metric=='auroc')].iloc[0]; rows.append([label,f'{o.auroc:.4f}',f'{f.auroc:.4f}',f'{n.auroc:.4f}',f'{n.ap:.5f}',f'{c.estimate:+.4f} [{c.ci_low:.4f}, {c.ci_high:.4f}]'])
table(out/'latex/label_supervised.tex','Supervised label sensitivity. Original saved metrics use 6,254 days; all other scores use the alternative 5,953-day cohort. The paired AUROC contrast compares alternative refit with original refit on that cohort.','tab:label_supervised','Model & Original AUROC & Frozen AUROC & Refit AUROC & Refit AP & Refit AUROC change [95\\% CI]',rows,'lrrrrl')
