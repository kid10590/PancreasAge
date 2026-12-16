import os, glob, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import to_hex
from scipy import stats

BASE=os.environ.get('PANCREASAGE_PACKAGE','/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202')
OUT=os.path.join(BASE,'FINAL_RESULTS_1202','10_Figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':12,
    'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,
    'savefig.bbox':'tight','savefig.dpi':300
})

# ---------- load HM3 full summary ----------
files=sorted(glob.glob(os.path.join(BASE,'gwas_regenie_hm3_results','gwas_chr*_hm3_catb_delta_with_t1_bc_cole.regenie.gz')))
dfs=[]
for f in files:
    d=pd.read_csv(f, sep=r'\s+', usecols=['CHROM','GENPOS','ID','ALLELE1','A1FREQ','BETA','SE','CHISQ','LOG10P'])
    dfs.append(d)
g=pd.concat(dfs, ignore_index=True)
g['P']=10**(-g['LOG10P'].astype(float))
g['CHROM']=g['CHROM'].astype(int); g['GENPOS']=g['GENPOS'].astype(float)
print('HM3 variants', len(g))
lam=float(np.median(g['CHISQ'].dropna())/stats.chi2.ppf(0.5,1))
print('lambda',lam)
# chromosome lengths and cumulative offsets
chroms=sorted(g['CHROM'].unique())
maxpos=g.groupby('CHROM')['GENPOS'].max().to_dict()
offset={}; cur=0
for c in chroms:
    offset[c]=cur; cur += maxpos[c]+1e6
g['cum']=g.apply(lambda r: offset[r.CHROM]+r.GENPOS, axis=1)

leads=pd.read_csv(os.path.join(BASE,'04_gwas','hm3','regenie_lead_loci.csv'))
leads['CHR']=leads['CHR'].astype(int)
leads['cum']=leads.apply(lambda r: offset[r.CHR]+r.BP, axis=1)
sig=pd.read_csv(os.path.join(BASE,'04_gwas','hm3','significant_snps.csv'))
sig.columns=[c.lstrip('#') for c in sig.columns]

# ---------- Figure 7 ----------
fig=plt.figure(figsize=(13,8.2))
gs=fig.add_gridspec(2,2, hspace=0.35, wspace=0.28)
ax=fig.add_subplot(gs[0,0])
cols=['#3b82bf','#a9c9e6']
for i,c in enumerate(chroms):
    dd=g[g.CHROM==c]
    ax.scatter(dd['cum'],dd['LOG10P'],s=2,color=cols[i%2],rasterized=True,linewidths=0)
ax.axhline(-np.log10(5e-8),ls='--',color='#c0392b',lw=1)
# labels (manual offsets)
off={ 'rs150001891':(0,1.0),'rs12190287':(0,0.8),'rs7837256':(0,0.8),'rs11992444':(0,0.8),
      'rs550057':(0,0.8),'rs11789114':(-0.08,0.5),'rs10739959':(0.05,0.2),'rs72802342':(0,0.8),
      'rs4887828':(0,0.8),'rs12949148':(0,0.8),'rs11660614':(0.1,0.8)}
for _,r in leads.iterrows():
    ax.annotate(r['lead'],(r['cum'],r['P']),xytext=(r['cum']+off.get(r['lead'],(0,.6))[0], -np.log10(r['P'])+off.get(r['lead'],(0,.6))[1]),
                fontsize=6.2,color='#b03a2e',ha='center',va='bottom',
                arrowprops=dict(arrowstyle='-',color='0.75',lw=.4))
ax.set_ylim(0,24.5)
ax.set_xlim(-0.01*cur,1.01*cur)
ax.set_xticks([offset[c]+maxpos[c]/2 for c in chroms[::2]])
ax.set_xticklabels([str(c) for c in chroms[::2]])
ax.set_xlabel('Chromosome'); ax.set_ylabel('−log$_{10}$(P)')
ax.set_title('(a) GWAS Manhattan', loc='left')

ax=fig.add_subplot(gs[0,1])
p=np.sort(g['P'].values); n=len(p)
exp=-np.log10((np.arange(1,n+1)-0.5)/n); obs=-np.log10(p)
idx=np.arange(0,n,max(1,n//120000))
ax.scatter(exp[idx],obs[idx],s=2,color='#2f6fa8',rasterized=True,linewidths=0)
ax.plot([0,exp.max()],[0,exp.max()],ls='--',color='#c0392b',lw=1)
ax.set_xlabel('Expected −log$_{10}$(P)'); ax.set_ylabel('Observed −log$_{10}$(P)')
ax.set_title('(b) QQ plot (λ = 1.079)', loc='left')

ax=fig.add_subplot(gs[1,0])
reg=g[(g.CHROM==16)&(g.GENPOS>=74500000)&(g.GENPOS<=76000000)]
ax.scatter(reg['GENPOS']/1e6,reg['LOG10P'],s=8,color='#2f6fa8',alpha=.85)
ax.axhline(-np.log10(5e-8),ls=':',color='0.45',lw=1)
lead=leads[leads.lead=='rs72802342'].iloc[0]
ax.scatter([lead.BP/1e6],[-np.log10(lead.P)],marker='*',s=130,color='#c0392b',zorder=5)
ax.annotate('rs72802342',(lead.BP/1e6,-np.log10(lead.P)),xytext=(lead.BP/1e6,-np.log10(lead.P)+1.2),ha='center',fontsize=8)
ax.set_xlabel('chr16 position (Mb)'); ax.set_ylabel('−log$_{10}$(P)')
ax.set_title('(c) CTRB1/CTRB2 locus', loc='left')

ax=fig.add_subplot(gs[1,1])
lf=leads.merge(sig,left_on='lead',right_on='ID')
lf=lf.sort_values('BETA')
y=np.arange(len(lf))
ax.errorbar(lf['BETA'],y,xerr=1.96*lf['SE'],fmt='o',color='#2e8b9a',ecolor='#2e8b9a',capsize=2,ms=5,lw=1)
ax.axvline(0,ls='--',color='k',lw=1)
ax.set_yticks(y); ax.set_yticklabels([f"chr{int(c)}:{s}" for c,s in zip(lf['CHR_x'] if 'CHR_x' in lf.columns else lf['CHROM'],lf['lead'])],fontsize=7)
ax.set_xlabel('β (years/allele)')
ax.set_title('(d) Lead SNP effects', loc='left')
fig.savefig(os.path.join(OUT,'Figure7_HM3_composite.png'))
fig.savefig(os.path.join(OUT,'Figure7_HM3_composite.pdf'))
plt.close(fig)

# ---------- Figure 8 ----------
mr=pd.read_csv(os.path.join(BASE,'07_mr','regenie_hm3','mr_summary_all.csv'))
harm=pd.read_csv(os.path.join(BASE,'07_mr','regenie_hm3','finngen_R12_T2D_strict','harmonised.csv'))
mainres=pd.read_csv(os.path.join(BASE,'07_mr','regenie_hm3','finngen_R12_T2D_strict','mr_main_results.csv'))
boot=pd.read_csv(os.path.join(BASE,'06_mediation','regenie','mediation_bootstrap.csv'))
prs=pd.read_csv(os.path.join(BASE,'05_prs','regenie_hm3','prs_apag_validation.csv'))
ind=pd.read_csv(os.path.join(BASE,'05_prs','regenie_hm3','prs_diabetes_independence.csv'))

fig=plt.figure(figsize=(12,15.8))
gs=fig.add_gridspec(4,6, height_ratios=[1.0,1.0,1.0,1.05], hspace=0.55, wspace=1.6)
# a path diagram
ax=fig.add_subplot(gs[0,0:2]); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
def box(x,y,w,h,txt,fs=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.015',fc='#eaf2fb',ec='#2f6fa8',lw=1.2))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs)
box(0.02,0.56,0.22,0.14,'rs72802342'); box(0.40,0.56,0.20,0.14,'APAG'); box(0.78,0.56,0.18,0.14,'T2D')
ax.add_patch(FancyArrowPatch((0.24,0.63),(0.40,0.63),arrowstyle='->',mutation_scale=14,lw=1.2))
ax.add_patch(FancyArrowPatch((0.60,0.63),(0.78,0.63),arrowstyle='->',mutation_scale=14,lw=1.2))
ax.text(0.32,0.78,'a = −0.39',ha='center',fontsize=8,color='#1f4e79')
ax.text(0.69,0.78,'b = 0.085',ha='center',fontsize=8,color='#1f4e79')
ax.add_patch(FancyArrowPatch((0.12,0.54),(0.86,0.47),connectionstyle='arc3,rad=-0.22',arrowstyle='->',mutation_scale=14,lw=1.2,color='#c0392b'))
ax.text(0.50,0.33,"c′ = −0.15",ha='center',fontsize=8,color='#c0392b')
ax.text(0.50,0.10,'a*b = −0.033 (95% CI −0.056 to −0.013)',ha='center',fontsize=8)
ax.set_title('a', loc='left', fontsize=13, fontweight='bold')

# b bootstrap
ax=fig.add_subplot(gs[0,2:4])
ax.hist(boot['indirect_effect'],bins=35,color='#2f6fa8',edgecolor='white',lw=.4)
ax.axvline(-0.0562,ls='--',color='#c0392b'); ax.axvline(-0.0127,ls='--',color='#c0392b')
ax.set_xlabel('Indirect effect (ab)'); ax.set_ylabel('Bootstrap count')
ax.set_title('b', loc='left', fontsize=13, fontweight='bold')

# c path estimates
ax=fig.add_subplot(gs[0,4:6])
labels=['a','b','c','c′','a*b']
est=np.array([-0.3939,0.0846,-0.1801,-0.1501,-0.0333])
lo=np.array([-0.6350,0.0660,-0.3379,-0.3087,-0.0562]); hi=np.array([-0.1573,0.1032,-0.0232,0.0095,-0.0127])
y=np.arange(len(labels))
cols=['#2f6fa8']*4+['#c0392b']
for i in range(len(labels)):
    ax.errorbar(est[i],y[i],xerr=[[est[i]-lo[i]],[hi[i]-est[i]]],fmt='o',color=cols[i],capsize=3,ms=5)
    ax.plot([lo[i],hi[i]],[y[i],y[i]],color=cols[i],lw=1.2)
ax.axvline(0,ls='--',color='k',lw=1)
ax.set_yticks(y[::-1]); ax.set_yticklabels(labels[::-1]); ax.set_xlabel('Effect')
ax.set_title('c', loc='left', fontsize=13, fontweight='bold')

# d forest across datasets
ax=fig.add_subplot(gs[1,0:3])
mr2=mr.copy()
order=['FinnGen R12 T2D (primary)','FinnGen finn-b-T2D','Sakaue 2021 T2D','Xue 2018 T2D','DIAMANTE 2022 EUR T2D','T2DGGI 2023 EUR T2D']
mr2['order']=mr2['outcome'].map({k:i for i,k in enumerate(order)})
mr2=mr2.sort_values('order')
y=np.arange(len(mr2))
for i,r in mr2.iterrows():
    c='#c0392b' if 'FinnGen R12 T2D (primary)'==r['outcome'] else '#2f6fa8'
    ax.errorbar(r['ivw_or'],y[list(mr2.index).index(i)],xerr=[[r['ivw_or']-r['ivw_lci']],[r['ivw_uci']-r['ivw_or']]],fmt='o',color=c,capsize=2,ms=5)
ax.axvline(1,ls='--',color='k',lw=1)
ax.set_xscale('log')
ax.set_yticks(y); ax.set_yticklabels([x.replace(' T2D','') for x in mr2['outcome']],fontsize=8)
ax.set_xticks([0.9,1.0,1.1,1.2,1.4,1.6]); ax.set_xticklabels(['0.9','1.0','1.1','1.2','1.4','1.6'])
ax.set_xlabel('OR per year of genetically predicted APAG')
ax.set_title('d', loc='left', fontsize=13, fontweight='bold')
ax.set_xlim(0.85,1.6)

# e scatter
ax=fig.add_subplot(gs[1,3:6])
cols3=['#2f6fa8','#2e8b9a','#c0392b']
for j,(_,r) in enumerate(harm.iterrows()):
    ax.errorbar(r['beta.exposure'],r['beta.outcome'],xerr=1.96*r['se.exposure'],yerr=1.96*r['se.outcome'],fmt='o',color=cols3[j%3],capsize=2,ms=5,label=r['SNP'])
    ax.annotate(r['SNP'],(r['beta.exposure'],r['beta.outcome']),xytext=(3,3),textcoords='offset points',fontsize=7)
ax.axhline(0,ls=':',color='0.5'); ax.axvline(0,ls=':',color='0.5')
ax.set_xlabel('SNP effect on APAG (years per allele)'); ax.set_ylabel('SNP effect on T2D (log OR per allele)')
ax.legend(fontsize=6.5,frameon=False,loc='lower left')
ax.set_title('e', loc='left', fontsize=13, fontweight='bold')

# f funnel
ax=fig.add_subplot(gs[2,0:3])
wr=harm['beta.outcome']/harm['beta.exposure']; prec=1/harm['se.outcome']
ax.scatter(wr,prec,color='#2f6fa8',s=30)
for x,yv,s in zip(wr,prec,harm['SNP']): ax.annotate(s,(x,yv),xytext=(3,3),textcoords='offset points',fontsize=7)
# IVW line (log OR per year)
mr0=mainres[mainres.method=='Inverse variance weighted'].iloc[0]
ax.axvline(mr0['b'],ls='--',color='#c0392b')
ax.set_xlabel('SNP Wald ratio (log OR per year of APAG)'); ax.set_ylabel('1/SE')
ax.set_title('f', loc='left', fontsize=13, fontweight='bold')

# g F stats
ax=fig.add_subplot(gs[2,3:6])
F=(harm['beta.exposure']/harm['se.exposure'])**2
y=np.arange(len(harm))
ax.barh(y,F,color='#c0392b',height=.55)
ax.axvline(10,ls='--',color='k',lw=1)
ax.set_yticks(y); ax.set_yticklabels(harm['SNP'],fontsize=8)
ax.set_xlabel('F-statistic'); ax.set_xlim(0,max(110,max(F)*1.15))
ax.set_title('g', loc='left', fontsize=13, fontweight='bold')

# h PRS association
ax=fig.add_subplot(gs[3,0:2])
xx=np.arange(2); beta=prs['beta_APAGPRS'].values; se=prs['se'].values
ax.errorbar(xx,beta,yerr=1.96*se,fmt='o',color='#2f6fa8',capsize=3,ms=6,label='APAG PRS')
ax.set_xticks(xx); ax.set_xticklabels(['UKB-PRS-\ndiscovery','UKB-PRS-\ntest'])
for i,(b,s,p) in enumerate(zip(beta,se,prs['P'])):
    ax.text(i,b+1.96*s+0.015,f'β = {b:.3f}\nP = {p:.1e}',ha='center',fontsize=6.5)
ax.set_ylabel('APAG difference per SD PRS (years)'); ax.set_ylim(0,0.33)
ax.set_title('h', loc='left', fontsize=13, fontweight='bold')

# i delta R2
ax=fig.add_subplot(gs[3,2:4])
dr=prs['delta_R2'].values*100
ax.bar(xx,dr,color=['#1f4e79','#2e8b9a'],width=.6)
ax.set_xticks(xx); ax.set_xticklabels(['UKB-PRS-\ndiscovery','UKB-PRS-\ntest'])
for i,v in enumerate(dr): ax.text(i,v+0.02,f'{v:.2f}%',ha='center',fontsize=8)
ax.set_ylabel('ΔR² in APAG (%)'); ax.set_ylim(0,0.62)
ax.set_title('i', loc='left', fontsize=13, fontweight='bold')

# j OR forest
ax=fig.add_subplot(gs[3,4:6])
rows=[]
rows.append(('T2D PRS (DIAMANTE)',ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['T2D_OR_perSD_M2'],ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['T2D_OR_low95_M2'],ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['T2D_OR_high95_M2'],'#7f8c8d'))
rows.append(('APAG PRS (DIAMANTE)',ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['APAG_OR_perSD_M2'],ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['APAG_OR_low95_M2'],ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['APAG_OR_high95_M2'],'#2f6fa8'))
rows.append(('APAG PRS no CTRB (DIAMANTE)',ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_without_CTRB12')].iloc[0]['APAG_OR_perSD_M2'],ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_without_CTRB12')].iloc[0]['APAG_OR_low95_M2'],ind[(ind.T2D_PRS=='DIAMANTE')&(ind.APAG_PRS=='APAG_PRS_without_CTRB12')].iloc[0]['APAG_OR_high95_M2'],'#2e8b9a'))
rows.append(('T2D PRS (FinnGen)',ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['T2D_OR_perSD_M2'],ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['T2D_OR_low95_M2'],ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['T2D_OR_high95_M2'],'#7f8c8d'))
rows.append(('APAG PRS (FinnGen)',ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['APAG_OR_perSD_M2'],ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['APAG_OR_low95_M2'],ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_full')].iloc[0]['APAG_OR_high95_M2'],'#2f6fa8'))
rows.append(('APAG PRS no CTRB (FinnGen)',ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_without_CTRB12')].iloc[0]['APAG_OR_perSD_M2'],ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_without_CTRB12')].iloc[0]['APAG_OR_low95_M2'],ind[(ind.T2D_PRS=='FinnGen')&(ind.APAG_PRS=='APAG_PRS_without_CTRB12')].iloc[0]['APAG_OR_high95_M2'],'#2e8b9a'))
yy=np.arange(len(rows))[::-1]
for yv,row in zip(yy,rows):
    ax.errorbar(row[1],yv,xerr=[[row[1]-row[2]],[row[3]-row[1]]],fmt='o',color=row[4],capsize=2,ms=4)
    ax.plot([row[2],row[3]],[yv,yv],color=row[4],lw=1)
ax.axvline(1,ls='--',color='k',lw=1)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows],fontsize=6.5)
ax.set_xlabel('OR per SD of indicated PRS'); ax.set_xlim(0.9,1.6)
ax.set_title('j', loc='left', fontsize=13, fontweight='bold')
fig.savefig(os.path.join(OUT,'Figure8_HM3_composite.png'))
fig.savefig(os.path.join(OUT,'Figure8_HM3_composite.pdf'))
plt.close(fig)

# ---------- Supplementary Fig 7: HM3 vs 550k comparison ----------
lc=pd.read_csv(os.path.join(BASE,'04_gwas','hm3','hm3_vs_550k_lead_comparison.csv'))
fig,axes=plt.subplots(1,2,figsize=(12,7.0))
ax=axes[0]
ax.scatter(lc['main_beta'],lc['hm3_beta'],s=45,color='#2f6fa8')
lims=[min(lc['main_beta'].min(),lc['hm3_beta'].min())-0.03,max(lc['main_beta'].max(),lc['hm3_beta'].max())+0.03]
ax.plot(lims,lims,ls='--',color='#c0392b',lw=1)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel('β (550k sensitivity, years/allele)'); ax.set_ylabel('β (HM3 primary, years/allele)')
r=np.corrcoef(lc['main_beta'],lc['hm3_beta'])[0,1]
ax.text(0.04,0.93,f'Pearson r = {r:.4f}',transform=ax.transAxes,fontsize=9)
for _,row in lc.iterrows():
    if row['lead'] in ['rs72802342','rs550057','rs4743935']:
        ax.annotate(row['lead'],(row['main_beta'],row['hm3_beta']),xytext=(4,4),textcoords='offset points',fontsize=7)
ax.set_title('(a) Shared lead effects', loc='left')
ax=axes[1]
rat=lc['hm3_beta']/lc['main_beta']; labels=['chr9:'+x if x=='rs4743935' else x for x in lc['lead']]
ax.barh(np.arange(len(lc)),rat,color='#2e8b9a',height=.55)
ax.axvline(1,ls='--',color='k',lw=1)
ax.set_yticks(np.arange(len(lc))); ax.set_yticklabels(labels,fontsize=8)
ax.set_xlim(0.9,1.1); ax.set_xlabel('HM3 / 550k β ratio')
ax.set_title('(b) Effect-size ratios', loc='left')
fig.tight_layout()
fig.savefig(os.path.join(OUT,'SuppFig7_HM3_vs_550k.png'))
fig.savefig(os.path.join(OUT,'SuppFig7_HM3_vs_550k.pdf'))
plt.close(fig)

# ---------- Supplementary Fig 8 PheWAS ----------
ph=pd.read_csv(os.path.join(BASE,'09_phewas','regenie_hm3_test_independent','phewas_results.csv'))
# roman chapter order
roman={'I':1,'II':2,'III':3,'IV':4,'V':5,'VI':6,'VII':7,'VIII':8,'IX':9,'X':10,'XI':11,'XII':12,'XIII':13,'XIV':14,'XV':15,'XVI':16,'XVII':17,'XVIII':18,'XIX':19,'XX':20,'XXI':21}
def chap_name(c):
    if c=='Other': return 'Other'
    return c.split(': ',1)[1]
def chap_num(c):
    if c=='Other': return 99
    return roman.get(c.split(':')[0],98)
ph['chap_num']=ph['chapter'].map(chap_num)
ph['chap_name']=ph['chapter'].map(chap_name)
ch_order=ph.sort_values('chap_num')['chap_name'].drop_duplicates().tolist()
# x jitter within chapter, sorted by P maybe
ph['chapter']=pd.Categorical(ph['chap_name'],categories=ch_order,ordered=True)
ph=ph.sort_values(['chapter','P'])
# assign x positions per chapter with random jitter
rng=np.random.default_rng(1)
chap_x={c:i for i,c in enumerate(ch_order)}
ph['x']=ph['chap_name'].map(chap_x)+rng.uniform(-0.35,0.35,len(ph))
# colors
palette=plt.get_cmap('tab20').colors
color_map={c:palette[i%len(palette)] for i,c in enumerate(ch_order)}
ph['color']=ph['chap_name'].map(color_map)

fig=plt.figure(figsize=(13,10))
gs=fig.add_gridspec(2,2,height_ratios=[1.0,1.0],hspace=0.55,wspace=0.35)
ax=fig.add_subplot(gs[0,:])
for c in ch_order:
    dd=ph[ph.chap_name==c]
    ax.scatter(dd['x'],dd['-log10P'],s=10,color=color_map[c],alpha=.85,linewidths=0)
ax.axhline(-np.log10(0.05/len(ph)),ls='--',color='#c0392b',lw=1)
ax.set_xticks(range(len(ch_order))); ax.set_xticklabels(ch_order,rotation=55,ha='right',fontsize=7)
ax.set_ylabel('−log$_{10}$(P)'); ax.set_xlabel('ICD-10 chapter')
ax.set_title(f'(a) PheWAS Manhattan (n = 16,102; {len(ph)} phenotypes)', loc='left')
ax=fig.add_subplot(gs[1,0])
for c in ch_order:
    dd=ph[ph.chap_name==c]
    ax.scatter(dd['OR'],dd['-log10P'],s=10,color=color_map[c],alpha=.85,linewidths=0)
ax.axhline(-np.log10(0.05),ls=':',color='0.45',lw=1)
ax.axhline(-np.log10(0.05/len(ph)),ls='--',color='#c0392b',lw=1)
ax.set_xscale('log'); ax.set_xlabel('OR per SD of APAG PRS'); ax.set_ylabel('−log$_{10}$(P)')
ax.set_title('(b) Volcano plot', loc='left')
ax=fig.add_subplot(gs[1,1])
top=ph.sort_values('P').head(20).iloc[::-1]
y=np.arange(len(top))
for i,(_,r) in enumerate(top.iterrows()):
    lo=np.exp(r['beta']-1.96*r['SE']); hi=np.exp(r['beta']+1.96*r['SE'])
    ax.errorbar(r['OR'],y[i],xerr=[[r['OR']-lo],[hi-r['OR']]],fmt='o',color=color_map[r['chap_name']],capsize=2,ms=4)
ax.axvline(1,ls='--',color='k',lw=1)
ax.set_yticks(y); ax.set_yticklabels([f"{r['phenotype']} (cases: {int(r['n_cases']):,})" for _,r in top.iterrows()],fontsize=6.5)
ax.set_xlabel('OR per SD of APAG PRS (95% CI; log scale)')
ax.set_title('(c) Top 20 nominal associations', loc='left')
fig.savefig(os.path.join(OUT,'SuppFig8_HM3_PheWAS.png'))
fig.savefig(os.path.join(OUT,'SuppFig8_HM3_PheWAS.pdf'))
plt.close(fig)

# ---------- Supplementary Fig 9: HM3 sensitivity ----------
sens=pd.read_csv(os.path.join(BASE,'11_gwas_sensitivity_hm3','lead_persistence_hm3.csv'))
models=[('disease','Disease'),('bmi','BMI'),('disease_bmi','Disease+BMI'),('case','Case status'),('healthy','Healthy only')]
mat=np.array([[row[f'{m}_ratio'] for m,lab in models] for _,row in sens.iterrows()])
fig,axes=plt.subplots(1,2,figsize=(12,6),gridspec_kw={'width_ratios':[1.5,1]})
ax=axes[0]
im=ax.imshow(np.log2(mat),cmap='RdBu_r',vmin=-0.5,vmax=0.5,aspect='auto')
ax.set_xticks(range(len(models))); ax.set_xticklabels([lab for m,lab in models],rotation=30,ha='right',fontsize=8)
ax.set_yticks(range(len(sens))); ax.set_yticklabels(sens['lead'],fontsize=7)
for i,row in sens.iterrows():
    for j,(m,lab) in enumerate(models):
        if row[f'{m}_sig']: ax.text(j,i,'*',ha='center',va='center',fontsize=9)
ax.set_title('(a) Lead effect ratio vs main HM3', loc='left')
cb=fig.colorbar(im,ax=ax,shrink=.8); cb.set_label('log$_2$(ratio)')
ax=axes[1]
summ=pd.read_csv(os.path.join(BASE,'11_gwas_sensitivity_hm3','full_model_lead_summary_hm3.csv'))
summ=pd.concat([pd.DataFrame([{'model':'main','n_significant':580,'n_leads':11}]),summ],ignore_index=True)
order=['main','disease','bmi','disease_bmi','case','healthy']
summ=summ.set_index('model').loc[order].reset_index()
y=np.arange(len(summ))
ax.barh(y,summ['n_significant'],color='#2f6fa8',height=.55)
ax.set_yticks(y); ax.set_yticklabels(summ['model'],fontsize=8)
ax.set_xlabel('Genome-wide significant SNPs'); ax.invert_yaxis()
for i,r in summ.iterrows(): ax.text(r['n_significant']+5,i,str(int(r['n_significant'])),va='center',fontsize=8)
ax.set_title('(b) Number of significant SNPs', loc='left')
fig.tight_layout()
fig.savefig(os.path.join(OUT,'SuppFig9_HM3_sensitivity.png'))
fig.savefig(os.path.join(OUT,'SuppFig9_HM3_sensitivity.pdf'))
plt.close(fig)

print('done')
