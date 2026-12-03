"""Plot native scripted contact feasibility; never label it learned performance."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);parser.add_argument('trace',type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results/scripted_physics_v2.png')
    args=parser.parse_args();report=json.loads(args.report.read_text());trace=json.loads(args.trace.read_text())
    t=np.array([r['step'] for r in trace])/60
    cube=np.array([r['cube'] for r in trace]);tool=np.array([r['tool'] for r in trace]);base=np.array([r['base'] for r in trace])
    q=np.array([r['q'] for r in trace]);qr=np.array([r['q_ref'] for r in trace])
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    axes[0,0].plot(t,base[:,0]-base[0,0],label='Base X travel')
    axes[0,0].plot(t,base[:,1]-base[0,1],label='Base Y travel');axes[0,0].set_ylabel('Displacement (m)');axes[0,0].legend()
    axes[0,1].plot(t,cube[:,2]-.67,label='Cube rise')
    axes[0,1].plot(t,tool[:,2]-.67,label='Tool height above initial cube center')
    axes[0,1].axhline(.08,color='gray',ls=':',label='Lift-height threshold')
    axes[0,1].axvline(report['first_success_simulated_seconds'],color='green',ls='--',label='First held success')
    axes[0,1].set_ylabel('Height (m)');axes[0,1].legend(fontsize=8)
    axes[1,0].plot(t,q[:,1],label='Measured joint 2')
    axes[1,0].plot(t,qr[:,1],ls='--',label='Command reference');axes[1,0].set_ylabel('Angle (rad)');axes[1,0].legend()
    axes[1,1].plot(t,np.max(abs(q-qr),axis=1));axes[1,1].set_ylabel('Maximum arm tracking error (rad)')
    for ax in axes.flat:ax.set_xlabel('Simulated time (s)');ax.grid(alpha=.2)
    fig.suptitle('Native scripted mobile grasp, lift and release — not a learned policy')
    fig.savefig(args.output,dpi=160);plt.close(fig)


if __name__=='__main__':main()
