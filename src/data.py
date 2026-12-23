# Partitions figées et chargement des images.
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_manifest(root):
    # Une ligne par image, avec des chemins relatifs à la racine de la catégorie.
    root = Path(root)
    rows = []
    for split in ("train", "test"):
        for path in sorted((root / split).glob("*/*")):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            defect = path.parent.name
            mask = ""
            if defect != "good":
                mask_path = root / "ground_truth" / defect / f"{path.stem}_mask.png"
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Masque manquant : {mask_path}")
                mask = mask_path.relative_to(root).as_posix()
            rows.append({"path": path.relative_to(root).as_posix(), "source_split": split,
                         "defect": defect, "label": int(defect != "good"),
                         "mask": mask, "sha256": sha256(path)})
    if not rows:
        raise ValueError(f"Aucune image trouvée dans {root}")
    return pd.DataFrame(rows)


def make_partitions(manifest, seed, n_val_normal=60, n_train_per_defect=5, n_val_defect=15):
    df = manifest.copy()
    df["partition"] = ""

    # Normales : le test officiel reste en test, on prélève la validation sur le train.
    normal_dev = df[(df.label == 0) & (df.source_split == "train")]
    val_index = normal_dev.sample(n=n_val_normal, random_state=seed).index
    df.loc[normal_dev.index, "partition"] = "train"
    df.loc[val_index, "partition"] = "val"
    df.loc[(df.label == 0) & (df.source_split == "test"), "partition"] = "test"

    # Défauts : même nombre par type en train, le reste est partagé entre val et test.
    defects = df[df.label == 1]
    train_index = defects.groupby("defect").sample(n=n_train_per_defect, random_state=seed).index
    rest = defects.drop(train_index)
    val_d, test_d = train_test_split(rest.index.to_numpy(), train_size=n_val_defect,
                                     stratify=rest.defect, random_state=seed)
    df.loc[train_index, "partition"] = "train"
    df.loc[val_d, "partition"] = "val"
    df.loc[test_d, "partition"] = "test"
    return df


def check_partitions(df, root):
    # Contrôles anti-fuite : couverture, doublons exacts, intégrité des fichiers.
    assert df.partition.isin(["train", "val", "test"]).all(), "Image sans partition"
    assert df.path.is_unique, "Chemin en double"
    crossing = df.groupby("sha256").partition.nunique()
    assert (crossing == 1).all(), "Image identique présente dans deux partitions"
    changed = [r.path for r in df.itertuples() if sha256(Path(root) / r.path) != r.sha256]
    assert not changed, f"Images modifiées depuis le gel : {changed[:5]}"


def load_or_create_partitions(root, csv_path, seed):
    csv_path = Path(csv_path)
    if csv_path.is_file():
        df = pd.read_csv(csv_path, keep_default_na=False)
        status = "relues"
    else:
        df = make_partitions(build_manifest(root), seed)
        status = "créées"
    check_partitions(df, root)
    if status == "créées":
        df.to_csv(csv_path, index=False)
    return df, status


def select(df, partition, allow_test=False):
    # Le test final est verrouillé pour éviter une utilisation accidentelle.
    if partition == "test" and not allow_test:
        raise PermissionError("Test final verrouillé : passer allow_test=True une seule fois.")
    return df[df.partition == partition].reset_index(drop=True)


def reduce_defects(train_df, n_per_type, seed):
    # Sous-ensembles emboîtés : les 2 défauts retenus font partie des 5, etc.
    defects = train_df[train_df.label == 1].sample(frac=1, random_state=seed)
    kept = defects.groupby("defect").head(n_per_type)
    return pd.concat([train_df[train_df.label == 0], kept]).reset_index(drop=True)


def load_images(df, root, size):
    # Images uint8 redimensionnées, de forme (N, H, W, 3).
    images = np.empty((len(df), size, size, 3), dtype=np.uint8)
    for i, path in enumerate(df.path):
        with Image.open(Path(root) / path) as im:
            images[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))
    return images
