#!/usr/bin/env python3
"""Plot the compressed-index TSV summaries using the repository plotting environment.

Inputs: results/phase3/<model>/{space,quality,latency,clip}.tsv.
Outputs: PNG figures in results/phase3/figures. Run with .venv/bin/python -I.
"""
import argparse
import csv
import os
from pathlib import Path

ROOT=Path(os.getenv('RESULTS_ROOT','results/phase3'))

def read(path):
    with path.open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f, delimiter='\t'))


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('models',nargs='*',default=['bm25','deepimpact','splade']); ap.add_argument('--partial',action='store_true'); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test:
        import io
        assert list(csv.DictReader(io.StringIO('x\ty\n1\t2\n'),delimiter='\t')) == [{'x':'1','y':'2'}]
        print('self-test passed'); return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'figures'; out.mkdir(parents=True,exist_ok=True)
    for model in a.models:
        space=read(ROOT/model/'space.tsv'); quality=read(ROOT/model/'quality.tsv'); latency=read(ROOT/model/'latency.tsv'); clips=read(ROOT/model/'clip.tsv')
        if not a.partial and any(r.get('partial') == '1' for rows in (space,quality,latency,clips) for r in rows): raise ValueError(f'{model}: partial results cannot be plotted as final')
        if not a.partial and (not space or not quality or not latency): raise ValueError(f'{model}: incomplete space/quality/latency data')
        fixed=[r for r in space if r['artifact'].endswith('.B128.fx') and not r['artifact'].startswith('clipB-')]
        fig,ax=plt.subplots(figsize=(max(8,len(fixed)*1.2),5)); bottoms=[0.]*len(fixed)
        for comp in ('docids','impacts','directory','lexicon','cb_map','codebooks','header','vocab'):
            vals=[8*int(r[comp])/int(r['postings']) for r in fixed]
            ax.bar(range(len(fixed)),vals,bottom=bottoms,label=comp); bottoms=[x+y for x,y in zip(bottoms,vals)]
        ax.set_xticks(range(len(fixed)),[r['artifact'] for r in fixed],rotation=55,ha='right'); ax.set_ylabel('bits / posting'); ax.legend(fontsize='small'); fig.tight_layout(); fig.savefig(out/f'{model}-space.png',dpi=180); plt.close(fig)
        for k in (10,1000):
            rows=[r for r in latency if f'.k{k}.' in r['report'] and 'anchor-' not in r['report'] and r.get('p95_ms')]
            if not rows:
                if a.partial: continue
                raise ValueError(f'{model}: missing k={k} latency')
            fig,ax=plt.subplots(figsize=(max(9,len(rows)*.25),5)); x=range(len(rows))
            ax.scatter(x,[float(r['mean_ms']) for r in rows],label='mean'); ax.scatter(x,[float(r['p95_ms']) for r in rows],label='p95')
            ax.set_xticks(list(x),[r['report'].removesuffix('.json') for r in rows],rotation=75,ha='right',fontsize=6); ax.set_ylabel('ms / query'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{model}-latency-k{k}.png',dpi=180); plt.close(fig)
        if not a.partial and model != 'bm25' and not clips: raise ValueError(f'{model}: missing clipping results')
        # Exception coding is compared with its actual low-base plus sidecar cost.
        costs={r['artifact']:float(r['bits_per_posting']) for r in space}
        costs.update({r['base']:float(r['total_bits_per_posting']) for r in clips if r['mode']=='B' and r['total_bits_per_posting']})
        for metric in ('tie_aware','ov10_f32'):
            points=[r for r in quality if r['set']=='dev' and r['artifact'] in costs and (r['artifact'].startswith(('lin-pt-b','kmeans-pt-p2-b','clipB-')))]
            if points:
                fig,ax=plt.subplots(figsize=(9,6))
                for r in points:
                    name=r['artifact']; b=name.startswith('clipB-')
                    ax.scatter(costs[name],float(r[metric]),marker='s' if b else 'o')
                    ax.annotate(name.replace('.B128.fx',''),(costs[name],float(r[metric])),fontsize=6)
                ax.set_xlabel('total bits / posting'); ax.set_ylabel('tie-aware Dev MRR@10' if metric=='tie_aware' else 'Overlap@10 vs f32')
                ax.set_title('Exception coding: fractions are not selected'); fig.tight_layout(); fig.savefig(out/f'{model}-exception-{metric}.png',dpi=180); plt.close(fig)
        rows=[r for r in clips if r['mode']=='A' and r['speedup_vs_unclipped'] and r['report']]
        if rows:
            fig,ax=plt.subplots(figsize=(max(8,len(rows)*.7),5))
            labels=[f"{r['base']} {r['order']} {'primed' if r['prime']=='True' else 'unprimed'} k={r['k']}" for r in rows]
            ax.bar(range(len(rows)),[float(r['speedup_vs_unclipped']) for r in rows]); ax.axhline(1,color='black',linewidth=.8)
            ax.set_xticks(range(len(rows)),labels,rotation=60,ha='right',fontsize=7); ax.set_ylabel('speedup vs unclipped'); fig.tight_layout(); fig.savefig(out/f'{model}-clipping-speedup.png',dpi=180); plt.close(fig)
        blocks=[r for r in space if r['artifact'] in [f'kmeans-pt-p2-b4.B{b}.fx' for b in (64,128,256)]]
        block_latency=[r for r in latency if r['report'].startswith('kmeans-pt-p2-b4.B') and (r['report'].endswith('.block.json') or ('.B128.' in r['report'] and r['report'].endswith('.e2.json')))]
        block_order = next((r['report'].split('.B64.fx.',1)[1].split('.',1)[0] for r in block_latency if '.B64.fx.' in r['report']), None)
        if block_order:
            block_latency = [r for r in block_latency if f'.fx.{block_order}.' in r['report']]
        if len(blocks)==3 and block_latency:
            fig,axes=plt.subplots(1,2,figsize=(10,4))
            for b in (64,128,256):
                sr=next(r for r in blocks if f'.B{b}.' in r['artifact']); axes[0].bar(str(b),float(sr['bits_per_posting']))
                for k in (10,1000):
                    vals=[float(r['mean_ms']) for r in block_latency if f'.B{b}.' in r['report'] and f'.k{k}.' in r['report']]
                    if vals: axes[1].scatter(b,sum(vals)/len(vals),label=f'k={k}' if b==64 else None)
            axes[0].set_ylabel('bits / posting'); axes[0].set_xlabel('block size'); axes[1].set_xlabel('block size'); axes[1].set_ylabel('ms / query'); axes[1].legend(); fig.tight_layout(); fig.savefig(out/f'{model}-block-ablation.png',dpi=180); plt.close(fig)
    print(f'wrote figures to {out}')

if __name__=='__main__': main()
