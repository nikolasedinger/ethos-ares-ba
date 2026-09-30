# HILBERT (PBS Pro) – wo läuft was

| Schritt | Wo | Wie |
|---|---|---|
| Code bearbeiten, committen | Laptop | git |
| Code hochladen | Laptop -> Storage-Server | `hpc/deploy.sh` |
| MIMIC, Container (.sif) hochladen | Laptop -> Storage-Server | `rsync` an `storage.hpc.rz.uni-duesseldorf.de` |
| Jobs abschicken, Status | Login-Knoten | `qsub`, `qstat -u $USER`, `qdel` |
| Alles, was rechnet oder Apptainer nutzt | Rechenknoten (Job) | `hpc/pbs/*.pbs` |

- Auf dem Cluster keinen Code editieren; Änderungen immer auf dem Laptop, dann deployen.
- GPU-Jobs: Queue `CUDA` (max. 72 h, max. 45 GPUs pro Nutzer). CPU-Jobs: `short` (2 h), `workq` (72 h), `HiMem`/`long` (168 h).
- MIMIC nur unter `/gpfs/project/$USER/data` (chmod 700), nie ins Home, nie ins Gruppenverzeichnis, nie in dieses Repo.
- Referenzstand der Reproduktion: Tag `ares-2d54383`.
