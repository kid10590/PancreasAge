import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.titlesize':11,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'savefig.bbox':'tight','savefig.dpi':300})
BASE=os.environ.get('PANCREASAGE_PACKAGE','/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202')
OUT=os.path.join(BASE,'FINAL_RESULTS_1202','10_Figures')
mr=pd.read_csv(os.path.join(BASE,'07_mr','regenie_hm3','mr_summary_all.csv'))
harm=pd.read_csv(os.path.join(BASE,'07_mr','regenie_hm3','finngen_R12_T2D_strict','harmonised.csv'))
mainres=pd.read_csv(os.path.join(BASE,'07_mr','regenie_hm3','finngen_R12_T2D_strict','mr_main_results.csv'))
boot=pd.read_csv(os.path.join(BASE,'06_mediation','regenie','mediation_bootstrap.csv'))
prs=pd.read_csv(os.path.join(BASE,'05_prs','regenie_hm3','prs_apag_validation.csv'))
ind=pd.read_csv(os.path.join(BASE,'05_prs','regenie_hm3','prs_diabetes_independence.csv'))

fig=plt.figure(figsize=(12,17.5))
outer=fig.add_gridspec(5,1,height_ratios=[1.0,1.0,1.0,1.05,1.0],hspace=0.42)
g0=fig.add_gridspec(1,3,width_ratios=[1.3,1.05,1.05],wspace=0.35)
# easier: use subgridspec
import matplotlib.gridspec as gridspec
g0=gridspec.GridSpecFromSubplotSpec(1,3,subplot_spec=outer[0],width_ratios=[1.35,1.0,1.0],wspace=0.32)
g1=gridspec.GridSpecFromSubplotSpec(1,2,subplot_spec=outer[1],width_ratios=[1,1],wspace=0.28)
g2=gridspec.GridSpecFromSubplotSpec(1,2,subplot_spec=outer[2],width_ratios=[1,1],wspace=0.28)
g3=gridspec.GridSpecFromSubplotSpec(1,2,subplot_spec=outer[3],width_ratios=[1,1],wspace=0.30)

# a
ax=fig.add_subplot(g0[0]); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
def box(x,y,w,h,txt,fs=8.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.010,rounding_size=0.012',fc='#eaf2fb',ec='#2f6fa8',lw=1.1))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs)
box(0.02,0.61,0.22,0.13,'rs72802342'); box(0.40,0.61,0.19,0.13,'APAG'); box(0.78,0.61,0.18,0.13,'T2D')
ax.add_patch(FancyArrowPatch((0.24,0.675),(0.40,0.675),arrowstyle='->',mutation_scale=12,lw=1.1))
ax.add_patch(FancyArrowPatch((0.59,0.675),(0.78,0.675),arrowstyle='->',mutation_scale=12,lw=1.1))
ax.text(0.32,0.81,'a = −0.39',ha='center',fontsize=8,color='#1f4e79')
ax.text(0.685,0.81,'b = 0.085',ha='center',fontsize=8,color='#1f4e79')
# direct-effect path routed below the boxes, not across them
ax.plot([0.12,0.12,0.87],[0.60,0.49,0.49],color='#c0392b',lw=1.1,solid_capstyle='round')
ax.add_patch(FancyArrowPatch((0.87,0.49),(0.87,0.60),arrowstyle='->',mutation_scale=12,lw=1.1,color='#c0392b'))
ax.text(0.50,0.405,"c′ = −0.15",ha='center',fontsize=8,color='#c0392b')
ax.text(0.50,0.14,'a*b = −0.033 (95% CI −0.056 to −0.013)',ha='center',fontsize=7.6)
ax.set_title('a',loc='left',fontsize=12,fontweight='bold')

# b
ax=fig.add_subplot(g0[1])
ax.hist(boot['indirect_effect'],bins=35,color='#2f6fa8',edgecolor='white',lw=.4)
ax.axvline(-0.0562,ls='--',color='#c0392b'); ax.axvline(-0.0127,ls='--',color='#c0392b')
ax.set_xlabel('Indirect effect (ab)'); ax.set_ylabel('Bootstrap count')
ax.set_title('b',loc='left',fontsize=12,fontweight='bold')

# c
ax=fig.add_subplot(g0[2])
labels=['a','b','c','c′','a*b']
est=np.array([-0.3939,0.0846,-0.1801,-0.1501,-0.0333])
lo=np.array([-0.6350,0.0660,-0.3379,-0.3087,-0.0562]); hi=np.array([-0.1573,0.1032,-0.0232,0.0095,-0.0127])
y=np.arange(len(labels))
cols=['#2f6fa8']*4+['#c0392b']
for i in range(len(labels)):
    ax.errorbar(est[i],y[i],xerr=[[est[i]-lo[i]],[hi[i]-est[i]]],fmt='o',color=cols[i],capsize=2,ms=4)
    ax.plot([lo[i],hi[i]],[y[i],y[i]],color=cols[i],lw=1)
ax.axvline(0,ls='--',color='k',lw=1)
ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlabel('Effect')
ax.set_title('c',loc='left',fontsize=12,fontweight='bold')

# d
ax=fig.add_subplot(g1[0])
order=['FinnGen R12 T2D (primary)','FinnGen finn-b-T2D','Sakaue 2021 T2D','Xue 2018 T2D','DIAMANTE 2022 EUR T2D','T2DGGI 2023 EUR T2D']
mr2=mr.copy(); mr2['ord']=mr2['outcome'].map({k:i for i,k in enumerate(order)}); mr2=mr2.sort_values('ord')
y=np.arange(len(mr2))
for yy,(_,r) in zip(y,mr2.iterrows()):
    c='#c0392b' if 'FinnGen R12 T2D (primary)'==r['outcome'] else '#2f6fa8'
    ax.errorbar(r['ivw_or'],yy,xerr=[[r['ivw_or']-r['ivw_lci']],[r['ivw_uci']-r['ivw_or']]],fmt='o',color=c,capsize=2,ms=4)
ax.axvline(1,ls='--',color='k',lw=1)
ax.set_xscale('log'); ax.set_xticks([0.9,1.0,1.1,1.2,1.4,1.6]); ax.set_xticklabels(['0.9','1.0','1.1','1.2','1.4','1.6'])
ax.set_yticks(y); ax.set_yticklabels([x.replace(' T2D','') for x in mr2['outcome']],fontsize=7)
ax.set_xlabel('OR per year of genetically predicted APAG')
ax.set_title('d',loc='left',fontsize=12,fontweight='bold'); ax.set_xlim(0.86,1.6)

# e
ax=fig.add_subplot(g1[1])
cmap={'rs72802342':'#c0392b','rs12949148':'#2f6fa8','rs11992444':'#2e8b9a'}
off={'rs72802342':(-42,-18),'rs12949148':(6,9),'rs11992444':(6,-13)}
for _,r in harm.iterrows():
    ax.errorbar(r['beta.exposure'],r['beta.outcome'],xerr=1.96*r['se.exposure'],yerr=1.96*r['se.outcome'],fmt='o',color=cmap[r['SNP']],capsize=2,ms=5)
    ax.annotate(r['SNP'],(r['beta.exposure'],r['beta.outcome']),xytext=off.get(r['SNP'],(5,5)),textcoords='offset points',fontsize=6.8)
ax.axhline(0,ls=':',color='0.5'); ax.axvline(0,ls=':',color='0.5')
ax.set_xlim(-0.47,0.24); ax.set_ylim(-0.145,0.035)
ax.set_xlabel('SNP effect on APAG (years per allele)'); ax.set_ylabel('SNP effect on T2D (log OR per allele)')
ax.set_title('e',loc='left',fontsize=12,fontweight='bold')

# f
ax=fig.add_subplot(g2[0])
wr=harm['beta.outcome']/harm['beta.exposure']; prec=1/harm['se.outcome']
ax.scatter(wr,prec,color='#2f6fa8',s=28)
for x,yv,s in zip(wr,prec,harm['SNP']):
    ax.annotate(s,(x,yv),xytext=(5,5),textcoords='offset points',fontsize=7)
mr0=mainres[mainres.method=='Inverse variance weighted'].iloc[0]
ax.axvline(mr0['b'],ls='--',color='#c0392b')
ax.set_xlabel('SNP Wald ratio (log OR per year of APAG)'); ax.set_ylabel('1/SE')
ax.set_title('f',loc='left',fontsize=12,fontweight='bold')

# g
ax=fig.add_subplot(g2[1])
F=(harm['beta.exposure']/harm['se.exposure'])**2
y=np.arange(len(harm))
ax.barh(y,F,color='#c0392b',height=.55)
ax.axvline(10,ls='--',color='k',lw=1)
ax.set_yticks(y); ax.set_yticklabels(harm['SNP'],fontsize=8)
ax.set_xlabel('F-statistic'); ax.set_xlim(0,112)
ax.set_title('g',loc='left',fontsize=12,fontweight='bold')

# h
ax=fig.add_subplot(g3[0])
xx=np.arange(2); beta=prs['beta_APAGPRS'].values; se=prs['se'].values
ax.errorbar(xx,beta,yerr=1.96*se,fmt='o',color='#2f6fa8',capsize=3,ms=5)
ax.set_xticks(xx); ax.set_xticklabels(['UKB-PRS-\ndiscovery','UKB-PRS-\ntest'])
for i,(b,s,p) in enumerate(zip(beta,se,prs['P'])):
    ax.text(i,b+1.96*s+0.012,f'β = {b:.3f}\nP = {p:.1e}',ha='center',fontsize=6.8)
ax.set_xlim(-0.35,1.35); ax.set_ylim(0,0.35)
ax.set_ylabel('APAG difference per SD PRS (years)')
ax.set_title('h',loc='left',fontsize=12,fontweight='bold')

# i
ax=fig.add_subplot(g3[1])
dr=prs['delta_R2'].values*100
ax.bar(xx,dr,color=['#1f4e79','#2e8b9a'],width=.55)
ax.set_xticks(xx); ax.set_xticklabels(['UKB-PRS-\ndiscovery','UKB-PRS-\ntest'])
for i,v in enumerate(dr): ax.text(i,v+0.02,f'{v:.2f}%',ha='center',fontsize=8)
ax.set_ylabel('ΔR² in APAG (%)'); ax.set_ylim(0,0.62); ax.set_xlim(-0.5,1.5)
ax.set_title('i',loc='left',fontsize=12,fontweight='bold')

# j full width
ax=fig.add_subplot(outer[4])
def get(dataset,prsname,col):
    r=ind[(ind.T2D_PRS==dataset)&(ind.APAG_PRS==prsname)].iloc[0]; return r[col]
rows=[
 ('T2D PRS (DIAMANTE)',get('DIAMANTE','APAG_PRS_full','T2D_OR_perSD_M2'),get('DIAMANTE','APAG_PRS_full','T2D_OR_low95_M2'),get('DIAMANTE','APAG_PRS_full','T2D_OR_high95_M2'),'#7f8c8d'),
 ('APAG PRS (DIAMANTE)',get('DIAMANTE','APAG_PRS_full','APAG_OR_perSD_M2'),get('DIAMANTE','APAG_PRS_full','APAG_OR_low95_M2'),get('DIAMANTE','APAG_PRS_full','APAG_OR_high95_M2'),'#2f6fa8'),
 ('APAG PRS no CTRB (DIAMANTE)',get('DIAMANTE','APAG_PRS_without_CTRB12','APAG_OR_perSD_M2'),get('DIAMANTE','APAG_PRS_without_CTRB12','APAG_OR_low95_M2'),get('DIAMANTE','APAG_PRS_without_CTRB12','APAG_OR_high95_M2'),'#2e8b9a'),
 ('T2D PRS (FinnGen)',get('FinnGen','APAG_PRS_full','T2D_OR_perSD_M2'),get('FinnGen','APAG_PRS_full','T2D_OR_low95_M2'),get('FinnGen','APAG_PRS_full','T2D_OR_high95_M2'),'#7f8c8d'),
 ('APAG PRS (FinnGen)',get('FinnGen','APAG_PRS_full','APAG_OR_perSD_M2'),get('FinnGen','APAG_PRS_full','APAG_OR_low95_M2'),get('FinnGen','APAG_PRS_full','APAG_OR_high95_M2'),'#2f6fa8'),
 ('APAG PRS no CTRB (FinnGen)',get('FinnGen','APAG_PRS_without_CTRB12','APAG_OR_perSD_M2'),get('FinnGen','APAG_PRS_without_CTRB12','APAG_OR_low95_M2'),get('FinnGen','APAG_PRS_without_CTRB12','APAG_OR_high95_M2'),'#2e8b9a'),
]
yy=np.arange(len(rows))[::-1]
for yv,row in zip(yy,rows):
    ax.errorbar(row[1],yv,xerr=[[row[1]-row[2]],[row[3]-row[1]]],fmt='o',color=row[4],capsize=2,ms=4)
    ax.plot([row[2],row[3]],[yv,yv],color=row[4],lw=1)
ax.axvline(1,ls='--',color='k',lw=1)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows],fontsize=7.2)
ax.set_xlabel('OR per SD of indicated PRS'); ax.set_xlim(0.9,1.6)
ax.set_title('j',loc='left',fontsize=12,fontweight='bold')
for s in fig.axes:
    pass
fig.savefig(os.path.join(OUT,'Figure8_HM3_composite.png'))
fig.savefig(os.path.join(OUT,'Figure8_HM3_composite.pdf'))
plt.close(fig)
print('fig8 v2 saved')
