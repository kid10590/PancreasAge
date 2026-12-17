import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':12,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','savefig.dpi':300})
BASE=os.environ.get('PANCREASAGE_PACKAGE','/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202')
OUT=os.path.join(BASE,'FINAL_RESULTS_1202','10_Figures')
lc=pd.read_csv(os.path.join(BASE,'04_gwas','hm3','hm3_vs_550k_lead_comparison.csv'))
fig,axes=plt.subplots(1,2,figsize=(12,7.0))
ax=axes[0]
ax.scatter(lc['main_beta'],lc['hm3_beta'],s=45,color='#2f6fa8',zorder=3)
lims=[-0.40,0.30]
ax.plot(lims,lims,ls='--',color='#c0392b',lw=1,zorder=1)
ax.set_xlim(lims); ax.set_ylim(-0.40,0.225)
ax.set_xlabel('β (550k sensitivity, years/allele)'); ax.set_ylabel('β (HM3 primary, years/allele)')
r=np.corrcoef(lc['main_beta'],lc['hm3_beta'])[0,1]
ax.text(0.04,0.93,f'Pearson r = {r:.4f}',transform=ax.transAxes,fontsize=9)
# label all 9 points manually; no leader lines
label_pos={
    'rs72802342': (-0.355, -0.350, 'left', 'center'),
    'rs12190287': (-0.130, -0.100, 'right', 'center'),
    'rs11992444': (0.080, 0.124, 'right', 'center'),
    'rs12949148': (0.092, 0.151, 'right', 'center'),
    'rs150001891': (0.105, 0.094, 'right', 'center'),
    'rs7837256': (0.156, 0.108, 'left', 'center'),
    'rs4887828': (0.128, 0.170, 'right', 'center'),
    'rs550057': (0.170, 0.205, 'right', 'center'),
    'rs4743935': (0.205, 0.160, 'left', 'center'),
}
for _,row in lc.iterrows():
    x,y,ha,va=label_pos[row['lead']]
    ax.annotate(row['lead'],(row['main_beta'],row['hm3_beta']),xytext=(x,y),textcoords='data',fontsize=7,ha=ha,va=va)
ax.set_title('(a) 550k lead variants',loc='left')
ax=axes[1]
rat=lc['hm3_beta']/lc['main_beta']; labels=['chr9:'+x if x=='rs4743935' else x for x in lc['lead']]
ax.barh(np.arange(len(lc)),rat,color='#2e8b9a',height=.55); ax.axvline(1,ls='--',color='k',lw=1)
ax.set_yticks(np.arange(len(lc))); ax.set_yticklabels(labels,fontsize=8); ax.set_xlim(0.9,1.1); ax.set_xlabel('HM3 / 550k β ratio')
ax.set_title('(b) Effect-size ratios',loc='left')
fig.tight_layout(); fig.savefig(os.path.join(OUT,'SuppFig7_HM3_vs_550k.png')); fig.savefig(os.path.join(OUT,'SuppFig7_HM3_vs_550k.pdf')); plt.close(fig)
print('supp7 v3 saved')
