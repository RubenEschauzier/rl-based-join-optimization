# WDBench baselines on the UGent HPC: G-CARE and FICE

Two batch jobs:

| Script | What it does | Cluster |
|---|---|---|
| `gcare.pbs` | G-CARE's non-learned estimators (cset, WanderJoin, JSUB, then SumRDF) on the WDBench validation queries | skiddo (720 GiB RAM) |
| `fice.pbs` | FICE: stage `prepare` builds its graph and exports the queries; stage `train` trains both variants | gallade (prepare), accelgor (train, GPU) |

Everything the jobs need is staged on the Virtual Wall in `~/hpc_stage`, on two nodes:
- `.224`: the code (`repo/`) and the graph arrays (`gcare_graph/`, 26 GB);
- `.214`: the WDBench dump, compressed (`truthy_direct_properties.nt.zst`, ~13 GB, plus `nt.md5`).

You copy both straight from the VW to the HPC, then submit. The jobs set up their own software (uv, Python, CMake, FICE's
locked environment); the only HPC module used is Boost, for G-CARE.

## 1. Once: storage

The jobs need ~400 GB: the dump unpacked (156 GB), FICE's graph cache, G-CARE's graph copies (~70 GB), the environments.
That is cluster scratch: the VO scratch below is your research group's share of the same fast shared file system as
your personal `$VSC_SCRATCH`, which is only 25 GB; extra space is given as VO quota.

1. Log in: `ssh vscXXXXX@login.hpc.ugent.be` (your VSC id).
2. `echo $VSC_SCRATCH_VO_USER`. If it prints a path, that is where the work goes. If it prints nothing, you are not in a
   VO yet: join the group's VO on https://account.vscentrum.be (or ask the group's VO admin).
3. `show_quota` shows the VO's quota. The default is 250 GB; mail hpc@ugent.be to raise it (ask for 1 TB, for "the
   WDBench knowledge graph, 1.25 billion triples, for cardinality estimation baselines").
4. `mkdir -p $VSC_SCRATCH_VO_USER/rljo` and note the full path (`echo $VSC_SCRATCH_VO_USER/rljo`), e.g.
   `/kyukon/scratch/gent/vo/000/gvo00000/vsc40000/rljo`. Below this is `HPCDIR`.

## 2. Once: copy the data (from your own machine)

Your HPC key has to be in your ssh agent (`ssh-add -l` lists it; `ssh-add ~/.ssh/<your HPC key>` adds it). `-A` lends
the agent to the VW node for this one command, so the VW can log in to the HPC as you without your key leaving
your machine. Replace `vscXXXXX` and `HPCDIR`:

```bash
# code + graph arrays (~28 GB, from .224)
ssh -A -J vw-bastion reschauz@10.2.32.224 \
  "rsync -a --info=progress2 ~/hpc_stage/repo ~/hpc_stage/gcare_graph vscXXXXX@login.hpc.ugent.be:HPCDIR/"

# the dump (~13 GB compressed, from .214). Only once ~/hpc_stage/zst.done exists on .214
ssh -A -J vw-bastion reschauz@10.2.32.214 \
  "rsync -a --info=progress2 ~/hpc_stage/truthy_direct_properties.nt.zst ~/hpc_stage/nt.md5 vscXXXXX@login.hpc.ugent.be:HPCDIR/"
```

If a copy breaks off, run the same command again: rsync continues.

Afterwards `HPCDIR` holds `repo/`, `gcare_graph/`, `truthy_direct_properties.nt.zst`, `nt.md5`.

## 3. Submit

Log in and go to the code: `ssh vscXXXXX@login.hpc.ugent.be`, then `cd $VSC_SCRATCH_VO_USER/rljo/repo`.
Submit from there (the job's own log goes to `HPCDIR/logs/`).

### G-CARE

```bash
module swap cluster/skiddo
module avail Boost                      # pick a line like Boost/1.83.0-GCC-13.2.0
qsub -v BOOST_MODULE=Boost/1.83.0-GCC-13.2.0 experiments/hpc/gcare.pbs
```

This runs cset, WanderJoin and JSUB. SumRDF goes in a second job, because its summary build can take very long
(on YAGO it was still running after 2 hours) and the other three should not wait for it. Submit it so that it
starts after the first one ends (`afterany`: also if the first fails):

```bash
qsub -W depend=afterany:<job id of the first> -v BOOST_MODULE=Boost/1.83.0-GCC-13.2.0,EST=sumrdf experiments/hpc/gcare.pbs
```

`qsub` prints the job id (e.g. `12345678.master.skiddo.gent.vsc`; the number is enough).

### FICE

Stage 1 builds FICE's graph on a big-memory node (no GPU). Whether it fits, and how long it takes, is itself a result:

```bash
module swap cluster/gallade
qsub -l nodes=1:ppn=32 -l mem=900gb experiments/hpc/fice.pbs
```

Stage 2 (train) on a GPU node, once stage 1 has finished. It trains fice_drop and then fice_censored, 35 epochs each
(as our own model on WDBench). That takes longer than one job may run (72 h), so submit a chain of jobs, each
starting when the one before ends. A job that hits the limit is killed; the next one continues the unfinished run
from the end of its last full epoch (FICE writes `checkpoints/last.pt` after every epoch). A job that finds
everything done ends at once, so an extra job in the chain costs nothing.

```bash
module swap cluster/accelgor
J=$(qsub -v STAGE=train -l nodes=1:ppn=48:gpus=1 -l mem=480gb experiments/hpc/fice.pbs); echo $J
for i in 1 2 3 4 5; do
  J=$(qsub -W depend=afterany:$J -v STAGE=train -l nodes=1:ppn=48:gpus=1 -l mem=480gb experiments/hpc/fice.pbs); echo $J
done
```

That is six jobs, at most 18 days. The first job's log (`logs/fice_train.log`) shows the time per epoch
("training time"); if six jobs are not enough, add more the same way after the last one.

## 4. Follow a job

| Command | Shows |
|---|---|
| `qstat` | your jobs on the current cluster: Q = waiting, R = running, C = finished |
| `qstat -f <id>` | details, also why it is waiting |
| `qdel <id>` | cancel a job |
| `tail -f $VSC_SCRATCH_VO_USER/rljo/logs/gcare_main.log` | live log (`gcare_sumrdf.log`, `fice_prepare.log`, `fice_train.log`) |

`qstat` only lists the cluster you swapped to (`module swap cluster/...`). You get mail when a job starts and ends
(`#PBS -m abe`).

Every stage continues where it stopped, so after a crash or the 72 h limit: fix the cause, submit the same command.

## 5. Results

- G-CARE: `HPCDIR/gcare_out/report.json` (coverage, timeouts, q-errors, time per estimate, peak memory) and
  `gcare_out/estimates/<estimator>.jsonl`.
- FICE stage 1: `HPCDIR/repo/data/pipeline/wdbench/methods/fice/graph_build.json` (time, peak memory, or the failure).
- FICE stage 2: `HPCDIR/repo/data/pipeline/wdbench/methods/fice/trained.json` (per variant: run directory, best
  checkpoint, epoch losses) and the runs under `methods/fice/runs/`.

Copy them back to your machine with `scp vscXXXXX@login.hpc.ugent.be:HPCDIR/gcare_out/report.json .`, or tell Claude
the path.

## If something fails

| Message | Cause, fix |
|---|---|
| `no VO scratch` | step 1.2 |
| `Disk quota exceeded` | step 1.3 |
| `module ... not found` | the Boost name: `module avail Boost` on that cluster, pass it with `-v BOOST_MODULE=...` |
| `curl ... uv` fails | the compute node has no internet: run the `curl` line from the script once on the login node |
| `exceeded memory limit` / killed (FICE prepare) | FICE does not fit: that is the result to record (graph_build.json says how far it got) |
| `no GPU visible` | stage 2 was not submitted on accelgor with `gpus=1` |
