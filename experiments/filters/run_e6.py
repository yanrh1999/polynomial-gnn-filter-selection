"""Execute the E6 schedule, committing each completed run and its curve together."""
import argparse
import json
import platform
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from storage import open_durable_db, save_backup
from data import manifest, prepare, descriptive
from policy import CANDIDATES, MODES, fit, choose

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS instances(instance_id TEXT PRIMARY KEY,stage TEXT,panel TEXT,cell TEXT,
 seed INTEGER,dataset TEXT,split INTEGER,config_json TEXT,stats_json TEXT);
CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY,started_utc TEXT,environment_json TEXT);
CREATE TABLE IF NOT EXISTS runs(instance_id TEXT,mode TEXT,session_id INTEGER,candidate TEXT,
 val_acc REAL,test_acc REAL,macro_f1 REAL,elapsed_s REAL,budget_s REAL,calibration_s REAL,
 updates INTEGER,fallback TEXT,status TEXT,pilots_json TEXT,diagnostics_json TEXT,details_json TEXT,
 PRIMARY KEY(instance_id,mode));
CREATE TABLE IF NOT EXISTS curves(instance_id TEXT,mode TEXT,point INTEGER,candidate TEXT,phase TEXT,
 step INTEGER,elapsed_s REAL,train_loss REAL,val_loss REAL,val_acc REAL,details_json TEXT,
 PRIMARY KEY(instance_id,mode,point));
CREATE TABLE IF NOT EXISTS errors(id INTEGER PRIMARY KEY,instance_id TEXT,mode TEXT,utc TEXT,reason TEXT);
CREATE TABLE IF NOT EXISTS dev_diagnostics(instance_id TEXT PRIMARY KEY,values_json TEXT);
"""


def stamp():
    return datetime.now(timezone.utc).isoformat()


def encode(obj):
    def scalar(x):
        if isinstance(x,np.ndarray):
            return x.tolist()
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    return json.dumps(obj,default=scalar,allow_nan=False)


def connect(args):
    con=open_durable_db(args.db,backup=args.backup)
    try:
        con.row_factory=sqlite3.Row
        con.executescript(SCHEMA)
        with con:
            con.execute("INSERT OR IGNORE INTO meta VALUES('profile',?)",(encode(args.profile),))
            experiment=dict(design="E6-20261125",candidates=list(CANDIDATES),policies=list(MODES),
                            hidden_width=64,optimizer="Adam",learning_rate=.01,dropout=0,weight_decay=0,
                            max_updates=200,pilot_updates=10,checkpoint_interval=10,budget_multiplier=30,
                            final_reserve_fraction=.1,bootstrap_draws=2000,primary_margin_pp=1,
                            preprocessing="train-node feature z-scores; undirected deduplicated edges, no loops",
                            training="float32 full batch",deadline="inclusive of diagnostics, pilots and preprocessing")
            con.execute("INSERT OR IGNORE INTO meta VALUES('experiment',?)",(encode(experiment),))
            if json.loads(con.execute("SELECT value FROM meta WHERE key='profile'").fetchone()[0]) != args.profile:
                raise ValueError("The demo and full schedules require distinct databases")
            con.executemany("INSERT OR IGNORE INTO instances VALUES(?,?,?,?,?,?,?,?,?)",
                [(i["instance_id"],i["stage"],i["panel"],i["cell"],i["seed"],i["dataset"],i["split"],
                  encode(i["config"]),None) for i in manifest(args.profile)])
    except BaseException:
        con.close()
        raise
    return con


def save(con,key,mode,session,result,*,stats=None):
    r=dict(result)
    curves=r.pop("curve",[])
    pilots=r.pop("pilots",{})
    diagnostics=r.pop("diagnostics",{})
    columns=("candidate","val_acc","test_acc","macro_f1","elapsed_s","budget_s","calibration_s","updates","fallback","status")
    values=[r.pop(k,None) for k in columns]
    with con:
        con.execute("INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (key,mode,session,*values,encode(pilots),encode(diagnostics),encode(r)))
        for index,point in enumerate(curves):
            row=dict(point)
            vals=[row.pop(k,None) for k in ("candidate","phase","step","elapsed_s","train_loss","val_loss","val_acc")]
            con.execute("INSERT INTO curves VALUES(?,?,?,?,?,?,?,?,?,?,?)",(key,mode,index,*vals,encode(row)))
        if stats is not None:
            con.execute("UPDATE instances SET stats_json=? WHERE instance_id=?",(encode(stats),key))


def get_frozen(con):
    row=con.execute("SELECT value FROM meta WHERE key='frozen'").fetchone()
    return json.loads(row[0]) if row else None


def freeze(con):
    if get_frozen(con):
        return
    n=con.execute("SELECT count(*) FROM instances WHERE stage='development'").fetchone()[0]
    rows=con.execute("""SELECT r.*,i.seed FROM runs r JOIN instances i USING(instance_id)
                      WHERE i.stage='development' AND mode LIKE 'reference:%' ORDER BY instance_id,mode""").fetchall()
    if len(rows)!=n*len(CANDIDATES):
        raise ValueError("Development is incomplete; resume the development stage before freeze")
    diagnostics={r[0]:json.loads(r[1]) for r in con.execute("SELECT * FROM dev_diagnostics")}
    records=[dict(instance_id=r["instance_id"],seed=r["seed"],candidate=r["mode"].split(":")[1],
                  val_acc=r["val_acc"],pilots=json.loads(r["pilots_json"]),
                  diagnostics=diagnostics[r["instance_id"]]) for r in rows]
    frozen=fit(records)
    with con:
        con.execute("INSERT INTO meta VALUES('frozen',?)",(encode(frozen),))
        con.execute("INSERT INTO meta VALUES('frozen_utc',?)",(encode(stamp()),))
    print("Development policies frozen.",flush=True)


def session_info(con, device, torch):
    packages={}
    for pkg in ("torch","torch-geometric","numpy","scipy","scikit-learn"):
        try:
            packages[pkg]=version(pkg)
        except PackageNotFoundError:
            packages[pkg]=None
    env=dict(device=str(device),device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor(),
             platform=platform.platform(),python=sys.version,packages=packages,cuda=torch.version.cuda,threads=torch.get_num_threads())
    with con:
        return con.execute("INSERT INTO sessions(started_utc,environment_json) VALUES(?,?)",(stamp(),encode(env))).lastrowid


def run(args,con):
    from training import evaluate
    import torch
    torch.set_num_threads(1)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    session=session_info(con,device,torch)
    if args.stage != "freeze":
        # Initialize Adam and the device before calibrating the first instance.
        started=time.perf_counter()
        parameter=torch.nn.Parameter(torch.zeros(1,device=device))
        optimizer=torch.optim.Adam([parameter])
        parameter.sum().backward()
        optimizer.step()
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        with con:
            con.execute("INSERT INTO meta VALUES(?,?)",(f"warmup_seconds_session_{session}",encode(time.perf_counter()-started)))
    start=time.monotonic()
    last_backup=start
    count=0
    stages=["development","freeze","assessment","real"] if args.stage=="all" else [args.stage]
    for stage in stages:
        if stage=="freeze":
            freeze(con)
            save_backup(con,args.backup)
            continue
        roster=[i for i in manifest(args.profile) if i["stage"]==stage]
        if not roster:
            continue
        frozen=get_frozen(con)
        if stage!="development" and not frozen:
            raise ValueError("Run development and freeze before assessment or real transfer")
        for index,item in enumerate(roster):
            key=item["instance_id"]
            modes=["reference:"+c for c in CANDIDATES]
            if stage!="development":
                modes.extend(MODES)
            # The cell index changes the order while the training seed remains paired between modes.
            np.random.default_rng([item["seed"],index,67]).shuffle(modes)
            done={r[0] for r in con.execute("SELECT mode FROM runs WHERE instance_id=?",(key,))}
            remaining=[m for m in modes if m not in done]
            if not remaining:
                continue
            data,stats=prepare(item,args.cache)
            if frozen is not None:
                data["pilot_chooser"]=lambda pilots,diagnostics: choose(frozen,"pilot",pilots,{},item["seed"])
            with con:
                con.execute("UPDATE instances SET stats_json=? WHERE instance_id=?",(encode(stats),key))
                if stage=="development":
                    con.execute("INSERT OR REPLACE INTO dev_diagnostics VALUES(?,?)",(key,encode(data["diagnose"]())))
            previous=con.execute("SELECT calibration_s,details_json FROM runs WHERE instance_id=? AND budget_s IS NOT NULL AND calibration_s>0 LIMIT 1",(key,)).fetchone()
            if previous:
                data["calibration_s"]=previous[0]
                data["preprocess_seconds"]=json.loads(previous[1])["preprocess_s"]
            for mode in remaining:
                def chooser(pilots,diagnostics):
                    return choose(frozen,mode,pilots,diagnostics,item["seed"])
                try:
                    result=evaluate(data,mode,chooser,item["seed"],device)
                    if result.get("budget_s") is not None and result.get("calibration_s",0)>0:
                        data["calibration_s"]=result["calibration_s"]
                    final_stats=None
                    if mode==remaining[-1]:
                        stats.update(descriptive(data))
                        final_stats=stats
                    save(con,key,mode,session,result,stats=final_stats)
                except Exception as e:
                    with con:
                        con.execute("INSERT INTO errors(instance_id,mode,utc,reason) VALUES(?,?,?,?)",
                                    (key,mode,stamp(),repr(e)))
                    raise
                count+=1
                if time.monotonic()-last_backup>=args.backup_seconds:
                    save_backup(con,args.backup)
                    last_backup=time.monotonic()
                if args.limit and count>=args.limit:
                    print(f"Session limit reached after {count} new runs. Resume with the same database.",flush=True)
                    return
            print(f"{stage} {index+1}/{len(roster)} | {count} new runs | {(time.monotonic()-start)/60:.1f} min",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["all","development","freeze","assessment","real","status"],default="all")
    parser.add_argument("--profile",choices=["full","demo"],default="full")
    parser.add_argument("--db",type=Path,default=Path("results/e6.db"),
                        help="Local SQLite database")
    parser.add_argument("--backup",type=Path,help="Optional separate SQLite snapshot")
    parser.add_argument("--backup-seconds",type=int,default=120)
    parser.add_argument("--cache",type=Path,default=Path("data-cache"))
    parser.add_argument("--device",choices=["auto","cuda","cpu"],default="cuda")
    parser.add_argument("--limit",type=int,help="Stop after this many new completed run records")
    args=parser.parse_args()
    with closing(connect(args)) as con:
        try:
            if args.stage=="status":
                print("Frozen:",bool(get_frozen(con)))
                for row in con.execute("""SELECT stage,count(*) FROM runs JOIN instances USING(instance_id) GROUP BY stage"""):
                    print(*row)
            else:
                run(args,con)
        finally:
            if args.stage!="status":
                save_backup(con,args.backup)


if __name__=="__main__":
    main()
